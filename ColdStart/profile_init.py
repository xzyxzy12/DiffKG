"""
ColdStart/profile_init.py

三段式冷启动:
1) 0 交互用户  —— 用画像锚点(GLOBAL_DOMAIN/DIMENSION 或路径)对应的实体 embedding
                     做平均,作为该用户的初始 embedding。
                     如果没有画像,退化为 user-user 平均池(相当于"群体均值先验")。
2) 稀疏交互用户(< threshold)—— 在初始 embedding 之上,叠加相似用户的加权融合;
                     final = alpha * self + (1-alpha) * Σ w_v * u_v
3) 充分交互用户 —— 不做改动,走 DiffKG 原路径。

关键设计:这个模块只在两个时机生效:
- prepareModel 之后(初始化 self.uEmbeds 的特定行)
- testEpoch 之前(可选的推理时融合,cold_start_mode='full' 时启用)
"""

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from Params import args
from ColdStart.user_similarity import build_user_user_similarity, detect_cold_users


# =========================================================
# 简单的"画像锚点"机制
# =========================================================
# 当数据集没有显式用户画像时,我们用以下规则提取每个用户的"兴趣锚点":
# - 训练集里该用户交互过的所有 item 的 embedding 平均;
# - 0 交互用户 -> 使用全局 item embedding 平均(群体先验)
#
# 如果数据集有 meta.json 提供了真实用户画像(比如领域偏好列表),
# 可以替换 _user_anchor_items 函数。
# =========================================================
def _user_anchor_items(trnMat_csr, user_idx, n_items, fallback_to_global=True):
    """
    返回一个用户的"锚点 item 索引列表"。
    - 如果用户有训练交互,返回他交互过的 item;
    - 否则返回 None,由调用方决定是否回退到全局先验。
    """
    if trnMat_csr[user_idx].nnz > 0:
        return trnMat_csr[user_idx].indices
    if fallback_to_global:
        return None  # 调用方使用全局先验
    return np.array([], dtype=np.int64)


# =========================================================
# 主入口:对模型的用户 embedding 做冷启动初始化
# =========================================================
class ColdStartInitializer:
    """
    一次性对训练前的 uEmbeds 做修改,让冷启动用户从有意义的位置开始训练。

    用法(在 Coach.prepareModel 之后调用):
        initializer = ColdStartInitializer(handler)
        initializer.apply_init(self.model)
    """

    def __init__(self, handler):
        self.handler = handler
        self.trnMat = handler.trnMat  # scipy.sparse
        self.n_users = self.trnMat.shape[0]
        self.n_items = self.trnMat.shape[1]

        # 检测冷启动用户
        self.is_cold, self.inter_count = detect_cold_users(self.trnMat, threshold=args.cold_threshold)
        n_cold = int(self.is_cold.sum())
        n_zero = int((self.inter_count == 0).sum())
        print(f"[ColdStart] 冷启动用户 {n_cold}/{self.n_users}(其中零交互 {n_zero})")

        # 构建 user-user 相似度图
        self.sim_indices, self.sim_weights = build_user_user_similarity(self.trnMat, top_k=args.sim_topk, metric="jaccard")

    @torch.no_grad()
    def apply_init(self, model):
        """
        修改 model.uEmbeds.data 中冷启动用户那几行。
        warm 用户(>= threshold 交互数)保持原 xavier 初始化不变。
        """
        device = model.uEmbeds.device

        # 全局 item embedding 平均(群体先验)
        item_embeds = model.eEmbeds.data[: self.n_items]  # (n_items, latdim)
        global_prior = item_embeds.mean(dim=0)  # (latdim,)

        # warm 用户的现有 uEmbeds(已 xavier 初始化)
        warm_mask = ~self.is_cold
        warm_idxs = np.where(warm_mask)[0]
        warm_idxs_t = torch.from_numpy(warm_idxs).long().to(device)

        # 先给所有 warm 用户做"基于其交互 item 的均值"作为参考
        # (只是为冷启动用户的"邻居加权"步骤准备,warm 用户本身不改 embedding)
        n_init_zero = 0
        n_init_anchor = 0
        n_init_neighbor = 0

        trn_csr = self.trnMat.tocsr()

        for u in range(self.n_users):
            if not self.is_cold[u]:
                continue  # warm 用户保持不变

            anchors = _user_anchor_items(trn_csr, u, self.n_items)

            if anchors is None or len(anchors) == 0:
                # 零交互用户:相似用户也找不到 -> 用全局先验
                # 但如果该用户有相似邻居,优先用邻居
                neigh_idxs = self.sim_indices[u]
                neigh_w = self.sim_weights[u]
                valid = neigh_idxs >= 0
                if valid.any():
                    n_idx = torch.from_numpy(neigh_idxs[valid]).long().to(device)
                    n_w = torch.from_numpy(neigh_w[valid]).float().to(device)
                    # 用邻居的 uEmbeds 加权求和(这些邻居都是 warm 的,uEmbeds 是 xavier
                    # 初始化的——所以严格说效果不如直接用邻居的 item-mean,我们改用 item-mean)
                    neigh_anchors = []
                    neigh_anchor_w = []
                    for i, n_id in enumerate(neigh_idxs[valid]):
                        n_anchor_items = trn_csr[int(n_id)].indices
                        if len(n_anchor_items) > 0:
                            n_mean = item_embeds[n_anchor_items].mean(dim=0)
                            neigh_anchors.append(n_mean)
                            neigh_anchor_w.append(neigh_w[valid][i])
                    if neigh_anchors:
                        stacked = torch.stack(neigh_anchors)  # (k, latdim)
                        ws = torch.tensor(neigh_anchor_w, device=device)
                        ws = ws / ws.sum()
                        init = (stacked * ws.unsqueeze(1)).sum(dim=0)
                        model.uEmbeds.data[u] = init
                        n_init_neighbor += 1
                        continue

                # 完全孤立的零交互用户:全局先验
                model.uEmbeds.data[u] = global_prior + 0.01 * torch.randn_like(global_prior)
                n_init_zero += 1
            else:
                # 有少量交互:用自身锚点 item 平均做主体,可选叠加邻居
                anchor_t = torch.from_numpy(anchors.copy()).long().to(device)
                self_part = item_embeds[anchor_t].mean(dim=0)

                # 叠加相似邻居(加权)
                neigh_idxs = self.sim_indices[u]
                neigh_w = self.sim_weights[u]
                valid = neigh_idxs >= 0
                if valid.any():
                    neigh_anchors = []
                    neigh_anchor_w = []
                    for i, n_id in enumerate(neigh_idxs[valid]):
                        n_anchor_items = trn_csr[int(n_id)].indices
                        if len(n_anchor_items) > 0:
                            n_mean = item_embeds[n_anchor_items].mean(dim=0)
                            neigh_anchors.append(n_mean)
                            neigh_anchor_w.append(neigh_w[valid][i])
                    if neigh_anchors:
                        stacked = torch.stack(neigh_anchors)
                        ws = torch.tensor(neigh_anchor_w, device=device)
                        ws = ws / ws.sum()
                        neigh_part = (stacked * ws.unsqueeze(1)).sum(dim=0)
                        init = args.cold_alpha * self_part + (1 - args.cold_alpha) * neigh_part
                    else:
                        init = self_part
                else:
                    init = self_part

                model.uEmbeds.data[u] = init
                n_init_anchor += 1

        print(f"[ColdStart] 初始化完成: anchor-based={n_init_anchor}, " f"neighbor-based={n_init_neighbor}, zero-prior={n_init_zero}")
        # 把相似度数据保存,推理时可能用
        self.sim_indices_t = torch.from_numpy(self.sim_indices).long().to(device)
        self.sim_weights_t = torch.from_numpy(self.sim_weights).float().to(device)
        self.is_cold_t = torch.from_numpy(self.is_cold).to(device)


# =========================================================
# 推理时融合:对 cold 用户在评估阶段用相似用户的 embedding 平滑
# =========================================================
@torch.no_grad()
def fuse_cold_user_embeds(usr_embeds: torch.Tensor, sim_indices: torch.Tensor, sim_weights: torch.Tensor, is_cold: torch.Tensor, alpha: float = 0.6) -> torch.Tensor:
    """
    对 cold 用户做推理时融合:
        new_u = alpha * u_self + (1-alpha) * Σ w_v * u_v   (only for cold)
    warm 用户保持不变。

    Args:
        usr_embeds: (n_users, d) 模型当前的用户 embedding
        sim_indices: (n_users, top_k) 相似邻居索引,-1 表示无效
        sim_weights: (n_users, top_k) 相似度权重(行归一化)
        is_cold:    (n_users,) bool,True 表示该用户为冷启动
        alpha: 自身权重

    Returns:
        融合后的 (n_users, d) tensor
    """
    if not bool(is_cold.any()):
        return usr_embeds

    device = usr_embeds.device
    n_users, d = usr_embeds.shape
    top_k = sim_indices.shape[1]

    # 把 -1 替换成 0,但同时把权重置 0(所以加权和是 0)
    safe_idx = sim_indices.clamp(min=0)  # (n_users, top_k)
    valid_mask = (sim_indices >= 0).float()  # (n_users, top_k)
    safe_weights = sim_weights * valid_mask  # 无效位置权重置 0

    # 取邻居的 embedding (n_users, top_k, d)
    neigh_embeds = usr_embeds[safe_idx]  # gather
    weighted = neigh_embeds * safe_weights.unsqueeze(-1)
    neigh_part = weighted.sum(dim=1)  # (n_users, d)

    # 仅对 cold 用户应用融合
    fused = alpha * usr_embeds + (1 - alpha) * neigh_part
    out = torch.where(is_cold.unsqueeze(-1), fused, usr_embeds)
    return out

"""
Metrics/extended_metrics.py

DiffKG 原代码只算 Recall@20 和 NDCG@20。这里扩展:
- 排序质量类:Recall@K, NDCG@K, HR@K, MRR@K  (K 列表可配)
- 多样性类:  Coverage@K (推荐覆盖了多少不同 item),
              ILD@K     (推荐列表的 item-item 不相似度均值,基于 KG 的 1-跳邻接 Jaccard)
- 冷启动专项:按用户训练交互数分桶 [0, 1-5, 6-20, 21+] 分别报指标

调用入口:
    from Metrics.extended_metrics import ExtendedEvaluator
    ev = ExtendedEvaluator(handler, ks=[5,10,20], use_full=args.full_metrics)
    metrics_dict = ev.evaluate(usrEmbeds, itmEmbeds)
"""

import json
import numpy as np
import scipy.sparse as sp
import torch


# =========================================================
# 单 batch 指标计算(向量化)
# =========================================================
def _recall_ndcg_hr_mrr_batch(top_locs: np.ndarray, tst_locs_list, batch_user_ids, ks):
    """
    对一个 batch 计算 Recall/NDCG/HR/MRR @K。
    top_locs:    (B, max_K) — 已经按分数排好序的 top-K item idx
    tst_locs_list: list[list[int]] — 完整测试集的 user → 真实正样本列表
    batch_user_ids: (B,) — 这个 batch 的 user idx
    ks:          List[int]

    返回: dict{ "Recall@K": sum_over_batch, ... }, 还有每个用户的命中数(用于分桶)
    每个指标是 batch 总和(后续除以总用户数)
    """
    B = top_locs.shape[0]
    max_k = max(ks)
    res = {f"Recall@{k}": 0.0 for k in ks}
    res.update({f"NDCG@{k}": 0.0 for k in ks})
    res.update({f"HR@{k}": 0.0 for k in ks})
    res.update({f"MRR@{k}": 0.0 for k in ks})

    # 每用户记录 (user_id, 命中数@max_k, recall@max_k) 用于后续分桶
    per_user_records = []

    log2_inv = 1.0 / np.log2(np.arange(2, max_k + 2))  # 1/log2(rank+2)

    for b in range(B):
        u_id = int(batch_user_ids[b])
        top = top_locs[b]  # (max_k,)
        gt = tst_locs_list[u_id]
        if gt is None or len(gt) == 0:
            continue
        gt_set = set(int(x) for x in gt)
        n_gt = len(gt_set)

        # 命中位置(1-indexed for MRR)
        hits = np.array([1 if int(t) in gt_set else 0 for t in top], dtype=np.int32)
        # ideal DCG @k = sum_{i=0}^{min(n_gt, k)-1} 1/log2(i+2)
        for k in ks:
            n_hit_k = int(hits[:k].sum())
            res[f"Recall@{k}"] += n_hit_k / n_gt
            res[f"HR@{k}"] += 1.0 if n_hit_k > 0 else 0.0
            # NDCG
            dcg = float((hits[:k] * log2_inv[:k]).sum())
            idcg_k = float(log2_inv[: min(n_gt, k)].sum())
            res[f"NDCG@{k}"] += (dcg / idcg_k) if idcg_k > 0 else 0.0
            # MRR @k (第一次命中位置的倒数)
            hit_pos = np.where(hits[:k] > 0)[0]
            res[f"MRR@{k}"] += (1.0 / (hit_pos[0] + 1)) if len(hit_pos) > 0 else 0.0

        per_user_records.append({"user": u_id, "n_gt": n_gt, "hits_at_max_k": int(hits.sum())})

    return res, per_user_records


# =========================================================
# 多样性指标
# =========================================================
def _build_item_item_jaccard(kg_dict, n_items, sample_pairs=None):
    """
    基于 KG 邻居构建 item-item Jaccard 相似度,只对推荐列表里的 item 对算(按需)。
    返回一个查询函数 get_sim(i, j) -> float。
    """
    # item -> set of KG neighbors (从 kg_dict 抽 item 部分)
    item_neigh = {}
    for h, r_t_list in kg_dict.items():
        if h >= n_items:
            continue
        item_neigh[h] = set(t for r, t in r_t_list)

    def get_sim(i, j):
        ni = item_neigh.get(int(i), set())
        nj = item_neigh.get(int(j), set())
        if not ni and not nj:
            return 0.0
        inter = len(ni & nj)
        union = len(ni | nj)
        return inter / union if union > 0 else 0.0

    return get_sim


def _coverage(top_locs_all, n_items):
    """
    Coverage@K = 推荐列表中出现过的 unique item 数 / n_items
    top_locs_all: (n_users, K) 整体 top-K 列表
    """
    unique_items = set(int(x) for row in top_locs_all for x in row)
    return len(unique_items) / n_items


def _ild(top_locs_all, get_sim, k):
    """
    Intra-List Diversity = 1 - 平均 item-item 相似度
    每个用户算一次,然后平均。
    """
    n_users = top_locs_all.shape[0]
    total = 0.0
    cnt = 0
    for u in range(n_users):
        items = top_locs_all[u][:k]
        if len(items) < 2:
            continue
        sims = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                sims.append(get_sim(items[i], items[j]))
        if sims:
            total += 1.0 - (sum(sims) / len(sims))
            cnt += 1
    return total / cnt if cnt > 0 else 0.0


# =========================================================
# 主评估器
# =========================================================
class ExtendedEvaluator:
    """
    支持开关式扩展评估。
    - 若 use_full=False:仅算 Recall@topk, NDCG@topk(与 DiffKG 原行为一致)
    - 若 use_full=True: 算 Recall/NDCG/HR/MRR 在多个 K + Coverage + ILD + 分桶
    """

    def __init__(self, handler, ks=None, use_full=False, topk_default=20):
        self.handler = handler
        self.use_full = use_full
        if ks is None:
            ks = [topk_default]
        self.ks = sorted(set(int(k) for k in ks))
        self.max_k = max(self.ks)

        # 训练集每用户交互数(用于分桶)
        trnMat = handler.trnMat
        csr = trnMat.tocsr()
        self.train_count = np.asarray((csr > 0).sum(axis=1)).flatten()

        # 多样性指标准备
        if use_full:
            self.get_item_sim = _build_item_item_jaccard(handler.kg_dict, handler.trnMat.shape[1])

    @torch.no_grad()
    def evaluate(self, usrEmbeds: torch.Tensor, itmEmbeds: torch.Tensor):
        """
        返回 dict,key 形如:
            'Recall@20', 'NDCG@20', 'HR@20', 'MRR@20',
            'Coverage@20', 'ILD@20',
            'Recall@20_cold', 'Recall@20_warm', ...
        """
        tstLoader = self.handler.tstLoader
        n_items = itmEmbeds.shape[0]
        n_users_total = usrEmbeds.shape[0]

        sums = {f"Recall@{k}": 0.0 for k in self.ks}
        sums.update({f"NDCG@{k}": 0.0 for k in self.ks})
        sums.update({f"HR@{k}": 0.0 for k in self.ks})
        sums.update({f"MRR@{k}": 0.0 for k in self.ks})

        all_top_locs = np.zeros((n_users_total, self.max_k), dtype=np.int64)
        all_eval_users = []
        all_per_user_records = []

        for usr, trnMask in tstLoader:
            usr = usr.long().cuda()
            trnMask = trnMask.cuda()
            allPreds = torch.mm(usrEmbeds[usr], itmEmbeds.T) * (1 - trnMask) - trnMask * 1e8
            _, topLocs = torch.topk(allPreds, self.max_k)
            topLocs_np = topLocs.cpu().numpy()
            usr_np = usr.cpu().numpy()

            res, per_user_records = _recall_ndcg_hr_mrr_batch(topLocs_np, self.handler.tstLoader.dataset.tstLocs, usr_np, self.ks)
            for k_, v_ in res.items():
                sums[k_] += v_
            all_per_user_records.extend(per_user_records)

            for i, u_id in enumerate(usr_np):
                all_top_locs[u_id] = topLocs_np[i]
                all_eval_users.append(int(u_id))

        # 平均(以测试用户数为分母)
        n_eval = len(all_eval_users)
        out = {k: v / n_eval for k, v in sums.items()} if n_eval > 0 else sums

        if not self.use_full:
            return out

        # 多样性
        eval_users_arr = np.array(all_eval_users)
        for k in self.ks:
            top_subset = all_top_locs[eval_users_arr][:, :k]
            out[f"Coverage@{k}"] = _coverage(top_subset, n_items)
            out[f"ILD@{k}"] = _ild(top_subset, self.get_item_sim, k)

        # 按训练交互数分桶
        buckets = {"0": lambda c: c == 0, "1-5": lambda c: (c >= 1) & (c <= 5), "6-20": lambda c: (c >= 6) & (c <= 20), "21+": lambda c: c >= 21}
        for bucket_name, fn in buckets.items():
            mask = fn(self.train_count)
            bucket_users = set(np.where(mask)[0])
            bucket_records = [r for r in all_per_user_records if r["user"] in bucket_users]
            n_b = len(bucket_records)
            if n_b == 0:
                for k in self.ks:
                    out[f"Recall@{k}_bucket_{bucket_name}"] = 0.0
                    out[f"NDCG@{k}_bucket_{bucket_name}"] = 0.0
                continue
            # 重算这个 bucket 的指标
            sub_users = np.array([r["user"] for r in bucket_records])
            sub_top = all_top_locs[sub_users]
            sub_res, _ = _recall_ndcg_hr_mrr_batch(sub_top, self.handler.tstLoader.dataset.tstLocs, sub_users, self.ks)
            for k in self.ks:
                out[f"Recall@{k}_bucket_{bucket_name}"] = sub_res[f"Recall@{k}"] / n_b
                out[f"NDCG@{k}_bucket_{bucket_name}"] = sub_res[f"NDCG@{k}"] / n_b
            out[f"NumUsers_bucket_{bucket_name}"] = n_b

        return out


def format_metrics_for_log(metrics: dict) -> str:
    """把指标字典格式化成一行 log 字符串"""
    parts = []
    main_keys = []
    bucket_keys = []
    other_keys = []
    for k in sorted(metrics.keys()):
        if "bucket" in k:
            bucket_keys.append(k)
        elif "@" in k:
            main_keys.append(k)
        else:
            other_keys.append(k)
    for k in main_keys + other_keys:
        parts.append(f"{k}={metrics[k]:.4f}")
    if bucket_keys:
        parts.append("|| ColdStart Buckets:")
        for k in bucket_keys:
            v = metrics[k]
            if isinstance(v, int) or (isinstance(v, float) and v.is_integer()):
                parts.append(f"{k}={int(v)}")
            else:
                parts.append(f"{k}={v:.4f}")
    return ", ".join(parts)

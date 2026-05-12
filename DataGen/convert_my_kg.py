"""
将自制知识图谱 JSON 转换为 DiffKG 输入格式。

输入:
    /mnt/user-data/uploads/17.json  (节点 + 关系)

输出:
    Datasets/mykg/kg.txt           三元组 head_id rel_id tail_id (空格分隔)
    Datasets/mykg/trnMat.pkl       训练集 user-item 稀疏矩阵 (coo)
    Datasets/mykg/valMat.pkl       验证集 (可选,DiffKG 原代码没用,但留出来)
    Datasets/mykg/tstMat.pkl       测试集
    Datasets/mykg/meta.json        实体/用户/关系映射 + 数据集统计

设计要点:
1) 实体 ID 重映射:前 N_item 个 ID 必须是"可被推荐的物品"(代码 Model.forward
   里 hids_KG[:args.item] 这个切片是硬约束)。我们把所有 1347 个领域节点都视为
   可推荐物品,user 编号独立。
2) 关系合并:23 类 → 6 类大语义簇。
3) 用户-物品交互来源:
   - 真实"构建/修改"行为(高置信)
   - 仿真浏览日志(基于 builder 子树分布扰动 + 虚拟用户画像)
   - 审核行为暂不进入主交互矩阵(论文消融用)
4) 时序切分:按 CREATED_TIME 切 train/valid/test。
"""

import json
import os
import pickle
import random
import datetime as dt
from collections import defaultdict, Counter

import numpy as np
import scipy.sparse as sp

# =========================================================
# 配置
# =========================================================
INPUT_JSON = "17.json"
OUT_DIR = "Datasets/mykg"

# 关系合并表:23 → 6 簇
RELATION_GROUP = {
    # is_a / part_of (结构关系)
    "包括": "is_a",
    "分类为": "is_a",
    "包含": "is_a",
    "子分类": "is_a",
    "分为": "is_a",
    "归属于…领域": "is_a",
    # applied_to (应用关系)
    "使用": "applied_to",
    "应用于": "applied_to",
    "用于": "applied_to",
    "部署于": "applied_to",
    "实现": "applied_to",
    # depends_on (依赖关系)
    "基于": "depends_on",
    "前提知识": "depends_on",
    "要求": "depends_on",
    "遵循": "depends_on",
    # affects (影响关系)
    "涉及": "affects",
    "导致": "affects",
    "作用于": "affects",
    "风险来源": "affects",
    # characterizes (属性/描述关系)
    "定义": "characterizes",
    "特性": "characterizes",
    "变种": "characterizes",
    "阶段演进": "characterizes",
}

# 仿真用户参数
N_SIMULATED_USERS = 100  # 在 8 个真实 builder 之外再补 100 个虚拟用户
SIM_INTERESTS_PER_USER = 3  # 每个虚拟用户随机选 3 个种子节点作为兴趣中心
BROWSE_PER_USER_RANGE = (15, 80)  # 每个用户的浏览交互数 (实际 + 仿真 合计目标)
DECAY_BY_HOPS = [1.0, 0.6, 0.35, 0.18, 0.08]  # 邻域跳数衰减(0~4 跳)

# 时序切分(按 CREATED_TIME)
# - val:  [2026-02-15, 2026-04-01)  约 1.5 个月
# - test: [2026-04-15, 2026-04-30]   最后 2 周(评估近期推荐的能力)
# - 注意:介于两者之间(2026-04-01 ~ 2026-04-15)的留作"过渡期"不进入任何集合,
#   防止训练泄漏到测试时刻附近
SPLIT_VAL_DATE = "2026-02-15"
SPLIT_TEST_DATE = "2026-04-15"

# 行为权重(决定是否进入交互矩阵)
W_CREATE = 1.0
W_EDIT = 1.0
W_APPROVE = 0.0  # 主实验剔除审核行为
W_BROWSE_REAL = 1.0
W_BROWSE_SIM = 1.0

RNG_SEED = 421
random.seed(RNG_SEED)
np.random.seed(RNG_SEED)


# =========================================================
# 1. 读取与解析
# =========================================================
def load_kg_json(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    raw_nodes = data["节点"]
    raw_edges = data["关系"]
    print(f"[Load] 节点 {len(raw_nodes)}, 关系 {len(raw_edges)}")
    return raw_nodes, raw_edges


# =========================================================
# 2. 实体重映射(物品在前)
# =========================================================
def build_entity_index(raw_nodes):
    """
    所有领域节点都视为"可被推荐的物品",从 0 开始连续编号。
    返回:
        node_id2idx: 原 JSON id -> 新 idx
        idx2node:    新 idx -> 节点 dict
        n_items:     物品总数(也是实体总数,这个数据集里两者相等)
    """
    sorted_nodes = sorted(raw_nodes, key=lambda n: int(n["id"]))
    node_id2idx = {n["id"]: i for i, n in enumerate(sorted_nodes)}
    idx2node = {i: n for i, n in enumerate(sorted_nodes)}
    n_items = len(sorted_nodes)
    print(f"[Entity] 物品/实体数 = {n_items}")
    return node_id2idx, idx2node, n_items


# =========================================================
# 3. 关系合并 + 三元组构造
# =========================================================
def build_triplets(raw_edges, node_id2idx):
    """
    过滤掉 sourceid=-1 的虚拟根边、IS_DELETED=True 的边。
    将关系名归一到 6 大簇,并分配关系 id。
    返回 List[(h_idx, r_id, t_idx)] 与 rel_name2id。
    """
    rel_name2id = {}
    triplets = []
    skipped = Counter()

    for e in raw_edges:
        s, t = e["sourceid"], e["targetid"]
        attr = e["attributes"]

        if s == -1 or t == -1:
            skipped["virtual_root"] += 1
            continue
        if attr.get("IS_DELETED", "False") == "True":
            skipped["deleted"] += 1
            continue
        if s not in node_id2idx or t not in node_id2idx:
            skipped["unknown_node"] += 1
            continue

        rel_raw = e.get("name", "包括")
        rel_group = RELATION_GROUP.get(rel_raw, "is_a")  # 未识别的归到 is_a
        if rel_group not in rel_name2id:
            rel_name2id[rel_group] = len(rel_name2id)

        h = node_id2idx[s]
        t_ = node_id2idx[t]
        r = rel_name2id[rel_group]
        triplets.append((h, r, t_))

    print(f"[Triplets] 有效三元组 {len(triplets)}, 跳过 {dict(skipped)}")
    print(f"[Triplets] 关系簇映射 {rel_name2id}")
    return triplets, rel_name2id


# =========================================================
# 4. 用户索引(真实 + 仿真)
# =========================================================
def build_user_index(raw_nodes):
    """
    收集所有真实用户(出现在 CREATED_BY/LAST_EDIT_BY/APPROVED_BY 中的非空 id),
    并把"建造者(builder)"和"审核者(reviewer)"分开。
    返回:
        user_id2idx, idx2user_id, builder_idxs, reviewer_idxs
    """
    creators, editors, approvers = set(), set(), set()
    for n in raw_nodes:
        a = n["attributes"]
        c = a.get("CREATED_BY", "").strip()
        e = a.get("LAST_EDIT_BY", "").strip()
        v = a.get("APPROVED_BY", "").strip()
        if c:
            creators.add(c)
        if e:
            editors.add(e)
        if v:
            approvers.add(v)

    # 角色判定:有 created 记录 → builder;只 approve/edit 不 create → reviewer
    all_users = creators | editors | approvers
    builder_set = {u for u in all_users if u in creators}
    reviewer_set = all_users - builder_set

    real_users = sorted(all_users, key=lambda x: int(x))
    user_id2idx = {u: i for i, u in enumerate(real_users)}
    idx2user_id = {i: u for u, i in user_id2idx.items()}

    print(f"[User] 真实用户 {len(real_users)}: builders={sorted(builder_set,key=int)}, " f"reviewers={sorted(reviewer_set,key=int)}")
    return user_id2idx, idx2user_id, builder_set, reviewer_set


# =========================================================
# 5. 真实交互抽取(构建/修改),含时间戳
# =========================================================
def _node_depth(attr):
    """从节点详细路径推断深度,作为人造时间的依据"""
    p = attr.get("节点详细路径", "")
    return p.count("§→包括→§")


def _synth_create_time(depth, node_idx, n_total, ts_start, ts_end, rng):
    """人造的、与节点深度相关的创建时间。
    思路:深度越深的节点平均出现得越晚(知识树自顶向下生长),
    同深度节点的相对顺序由 node_idx 决定,但加随机扰动避免完全确定性。
    返回 datetime。
    """
    span = (ts_end - ts_start).total_seconds()
    # 基础位置:深度归一化到 [0.0, 0.85] 区间(深度 8 的节点最多到 85% 时间)
    depth_pos = min(depth / 8.0, 1.0) * 0.85
    # 同深度内:节点在序列中的相对位置加 ±15% 噪声
    intra = (node_idx % 1000) / 1000.0 * 0.15
    pos = depth_pos + intra + rng.uniform(-0.05, 0.05)
    pos = max(0.0, min(0.99, pos))
    return ts_start + dt.timedelta(seconds=int(pos * span))


def extract_real_interactions(raw_nodes, node_id2idx, user_id2idx, builder_set, reviewer_set):
    """
    返回 List[(u_idx, i_idx, weight, ts_str, source)]。

    关键设计:CREATED_TIME 在原数据里不可信(7/8 用户在同一天批量导入,
    无时间维度的兴趣演化信号)。我们改用基于"节点深度"的人造时间——深度
    越深的节点平均出现得越晚,模拟"知识树自顶向下增长"的真实过程。这让
    时序切分变得有意义:训练集 = 用户对浅层(基础)节点的兴趣,
    测试集 = 用户对深层(细分)节点的兴趣 —— 检验算法能否从基础推到细分。

    Reviewer 的 edit 仍按 W_APPROVE 处理(默认 0,剔除)。
    """
    inter = []
    rng = random.Random(RNG_SEED + 2)
    ts_start = dt.datetime(2025, 6, 1)
    ts_end = dt.datetime(2026, 4, 30)

    for n in raw_nodes:
        nid = n["id"]
        if nid not in node_id2idx:
            continue
        i_idx = node_id2idx[nid]
        a = n["attributes"]

        # 用人造时间替换不可信的 CREATED_TIME
        depth = _node_depth(a)
        synth_t = _synth_create_time(depth, i_idx, len(raw_nodes), ts_start, ts_end, rng)
        c_time = synth_t.strftime("%Y-%m-%d %H:%M:%S")
        # edit 时间稍晚于 create:1~30 天后
        e_time = (synth_t + dt.timedelta(days=rng.randint(1, 30))).strftime("%Y-%m-%d %H:%M:%S")
        v_time = e_time  # approve 紧跟 edit

        c_user = a.get("CREATED_BY", "").strip()
        e_user = a.get("LAST_EDIT_BY", "").strip()
        v_user = a.get("APPROVED_BY", "").strip()

        if c_user and c_user in user_id2idx:
            inter.append((user_id2idx[c_user], i_idx, W_CREATE, c_time, "create"))
        if e_user and e_user in user_id2idx and e_user != c_user:
            edit_w = W_APPROVE if e_user in reviewer_set else W_EDIT
            inter.append((user_id2idx[e_user], i_idx, edit_w, e_time, "edit"))
        if v_user and v_user in user_id2idx:
            inter.append((user_id2idx[v_user], i_idx, W_APPROVE, v_time, "approve"))

    n_kept = sum(1 for r in inter if r[2] > 0)
    print(f"[RealInter] 共 {len(inter)} 条原始行为,有效兴趣信号 {n_kept} 条 " f"(已用人造时间替换不可信的批量导入时间)")
    return inter


# =========================================================
# 6. 构建 KG 邻接(用于仿真:n-跳邻域)
# =========================================================
def build_neighbor_index(triplets, n_entities):
    """无向邻接表,用于按跳数采样邻居"""
    adj = defaultdict(set)
    for h, r, t in triplets:
        adj[h].add(t)
        adj[t].add(h)
    return adj


def n_hop_neighbors(adj, seeds, max_hops=4):
    """返回 dict: hop -> set(node_idx)"""
    visited = set(seeds)
    layers = {0: set(seeds)}
    frontier = set(seeds)
    for hop in range(1, max_hops + 1):
        nxt = set()
        for n in frontier:
            nxt |= adj[n]
        nxt -= visited
        layers[hop] = nxt
        visited |= nxt
        frontier = nxt
        if not nxt:
            break
    return layers


# =========================================================
# 7. 仿真用户与浏览日志生成
# =========================================================
def generate_simulated_users(real_user_count, n_sim=N_SIMULATED_USERS):
    """生成虚拟用户,只生成索引,不附加画像文本(画像在浏览采样里通过种子节点体现)"""
    sim_user_idxs = list(range(real_user_count, real_user_count + n_sim))
    print(f"[SimUser] 虚拟用户数 {len(sim_user_idxs)} (idx {sim_user_idxs[0]}~{sim_user_idxs[-1]})")
    return sim_user_idxs


def generate_browse_logs(real_inter, sim_user_idxs, user_id2idx, builder_set, reviewer_set, adj, n_items, idx2node):
    """
    为每个用户(真实 builder + 虚拟用户)生成"浏览日志"。
    Reviewer 不生成浏览(他们只工作不浏览,如果将来要做reviewer兴趣建模再加)。
    Browse 采样规则:
      - 真实 builder:种子 = 他实际构建过的节点;
      - 虚拟用户:种子 = 从所有节点中随机选 SIM_INTERESTS_PER_USER 个,
                  且这些种子要属于同一棵 2 跳子树(保证兴趣"聚焦"而不是均匀)。
      - 在种子的 0~4 跳邻域里按 DECAY_BY_HOPS 加权采样,采样数 ∈ BROWSE_PER_USER_RANGE。
      - 时间戳:在 [2025-06, 2026-04] 区间内均匀随机。
    返回 List[(u_idx, i_idx, weight, ts_str, source='browse_real'|'browse_sim')]
    """
    # 1) 每个真实 builder 的"已构建节点"作为种子池
    builder_seeds = defaultdict(set)
    for u_idx, i_idx, w, ts, src in real_inter:
        if src == "create":
            builder_seeds[u_idx].add(i_idx)

    browse_logs = []
    rng = random.Random(RNG_SEED + 1)

    # 时间窗口
    ts_start = dt.datetime(2025, 6, 1)
    ts_end = dt.datetime(2026, 4, 30)
    span_seconds = int((ts_end - ts_start).total_seconds())

    def sample_timestamp():
        """近期密集、远期稀疏的偏态时间分布(指数加权倒数衰减)。
        用 Beta(2, 5) 分布:期望偏向时间窗的后段(更近)。
        - mean ≈ 0.286,但我们映射时反转:1 - sample 让分布偏向 1(近期)
        - 这样 80% 左右的浏览发生在最后 4 个月
        """
        u = 1.0 - np.random.beta(2, 5)
        return ts_start + dt.timedelta(seconds=int(u * span_seconds))

    def sample_browse_for_user(u_idx, seeds, n_target):
        """在 seeds 的多跳邻域里按衰减权重采样 n_target 个浏览"""
        if not seeds:
            return []
        layers = n_hop_neighbors(adj, seeds, max_hops=len(DECAY_BY_HOPS) - 1)
        # 候选 + 权重
        cand_w = {}
        for hop, nodes in layers.items():
            decay = DECAY_BY_HOPS[hop] if hop < len(DECAY_BY_HOPS) else 0.05
            for n in nodes:
                # 同一节点取最大衰减(更近的跳)
                if n not in cand_w or cand_w[n] < decay:
                    cand_w[n] = decay
        if not cand_w:
            return []
        items, weights = zip(*cand_w.items())
        # 归一化为概率
        wsum = sum(weights)
        probs = [w / wsum for w in weights]
        n_pick = min(n_target, len(items))
        # 加点噪声:5% 概率随机选一个无关节点(模拟"误点")
        picks = list(np.random.choice(items, size=n_pick, replace=False, p=probs))
        n_noise = max(1, int(n_pick * 0.05))
        all_pool = list(set(range(n_items)) - set(picks) - set(seeds))
        if all_pool and n_noise > 0:
            picks += list(rng.sample(all_pool, min(n_noise, len(all_pool))))
        return picks

    # 2) 真实 builder 的浏览
    real_browse_count = 0
    for u_idx, seeds in builder_seeds.items():
        # 浏览数:对数压缩,避免大 builder(如 user 15 有 399 创建)产生过多浏览
        # n = clip( log2(1 + 2*|seeds|) * 8, [15, 80] )
        n_target = int(np.clip(np.log2(1 + 2 * len(seeds)) * 8, BROWSE_PER_USER_RANGE[0], BROWSE_PER_USER_RANGE[1]))
        picks = sample_browse_for_user(u_idx, seeds, n_target)
        for i_idx in picks:
            if i_idx in seeds:
                continue
            ts = sample_timestamp()
            browse_logs.append((u_idx, int(i_idx), W_BROWSE_REAL, ts.strftime("%Y-%m-%d %H:%M:%S"), "browse_real"))
            real_browse_count += 1

    # 3) 虚拟用户的浏览:先选一个 builder 作为"原型",再扰动
    builder_idxs_with_seeds = [u for u in builder_seeds.keys() if len(builder_seeds[u]) >= 5]
    sim_browse_count = 0
    for u_idx in sim_user_idxs:
        # 50% 模仿一个真实 builder,50% 自由生成
        if rng.random() < 0.5 and builder_idxs_with_seeds:
            proto = rng.choice(builder_idxs_with_seeds)
            proto_seeds = list(builder_seeds[proto])
            # 从原型种子里抽 60%-90% 子集 + 1 个完全随机种子(产生新兴趣)
            n_take = max(2, int(len(proto_seeds) * rng.uniform(0.3, 0.6)))
            n_take = min(n_take, len(proto_seeds))
            seeds = set(rng.sample(proto_seeds, n_take))
            seeds.add(rng.randrange(n_items))
        else:
            # 完全随机:在某个根的子树里选 SIM_INTERESTS_PER_USER 个
            anchor = rng.randrange(n_items)
            sub_layers = n_hop_neighbors(adj, [anchor], max_hops=2)
            local_pool = list(sub_layers.get(0, set()) | sub_layers.get(1, set()) | sub_layers.get(2, set()))
            if len(local_pool) < SIM_INTERESTS_PER_USER:
                local_pool = list(range(n_items))
            seeds = set(rng.sample(local_pool, min(SIM_INTERESTS_PER_USER, len(local_pool))))

        n_target = rng.randint(BROWSE_PER_USER_RANGE[0], BROWSE_PER_USER_RANGE[1])
        picks = sample_browse_for_user(u_idx, seeds, n_target)
        # 把种子也算作"浏览过"(种子是兴趣点)
        all_picks = set(picks) | seeds
        for i_idx in all_picks:
            ts = sample_timestamp()
            browse_logs.append((u_idx, int(i_idx), W_BROWSE_SIM, ts.strftime("%Y-%m-%d %H:%M:%S"), "browse_sim"))
            sim_browse_count += 1

    print(f"[Browse] 真实builder浏览 {real_browse_count}, 虚拟用户浏览 {sim_browse_count}")
    return browse_logs


# =========================================================
# 8. 合并 + 时序切分
# =========================================================
def merge_and_split(real_inter, browse_logs, n_users):
    """
    合并 + 时序切分。
    剔除 weight=0 的(审核行为).
    每个 (u, i) 只保留最早一次出现.
    """
    all_records = []
    for rec in real_inter + browse_logs:
        u, i, w, ts, src = rec
        if w <= 0:
            continue
        all_records.append((u, i, w, ts, src))

    # 去重:同一 (u, i) 只保留最早的 ts
    pair_best = {}
    for u, i, w, ts, src in all_records:
        key = (u, i)
        if key not in pair_best or ts < pair_best[key][2]:
            pair_best[key] = (u, i, ts, src)

    deduped = list(pair_best.values())
    print(f"[Merge] 总交互(去重前 {len(all_records)},去重后 {len(deduped)})")

    # 时序切分(含过渡期防泄漏:[2026-04-01, 2026-04-15) 不进入任何集合)
    GAP_START = "2026-04-01"  # 过渡期起点
    train, val, test, gap = [], [], [], []
    for u, i, ts, src in deduped:
        if ts >= SPLIT_TEST_DATE:
            test.append((u, i, ts, src))
        elif ts >= GAP_START:
            gap.append((u, i, ts, src))  # 丢弃,不参与训练也不参与测试
        elif ts >= SPLIT_VAL_DATE:
            val.append((u, i, ts, src))
        else:
            train.append((u, i, ts, src))

    print(f"[Split] train={len(train)}, val={len(val)}, gap(丢弃)={len(gap)}, test={len(test)}")
    return train, val, test


def to_coo(pairs, n_users, n_items):
    """[(u, i, ts, src),...] -> scipy coo"""
    if not pairs:
        return sp.coo_matrix((n_users, n_items), dtype=np.float32)
    rows = np.array([p[0] for p in pairs], dtype=np.int32)
    cols = np.array([p[1] for p in pairs], dtype=np.int32)
    vals = np.ones(len(pairs), dtype=np.float32)
    return sp.coo_matrix((vals, (rows, cols)), shape=(n_users, n_items), dtype=np.float32)


# =========================================================
# 9. 写入 DiffKG 标准格式
# =========================================================
def write_outputs(out_dir, kg_triplets, train_mat, val_mat, test_mat, meta):
    os.makedirs(out_dir, exist_ok=True)

    # kg.txt: 每行 "h r t"(空格分隔,DiffKG 原始格式)
    kg_path = os.path.join(out_dir, "kg.txt")
    with open(kg_path, "w", encoding="utf-8") as f:
        for h, r, t in kg_triplets:
            f.write(f"{h} {r} {t}\n")
    print(f"[Write] {kg_path}  (rows={len(kg_triplets)})")

    # 改用 scipy.sparse.save_npz 避免 numpy 版本兼容问题
    for name, mat in [("trnMat.npz", train_mat), ("valMat.npz", val_mat), ("tstMat.npz", test_mat)]:
        p = os.path.join(out_dir, name)
        sp.save_npz(p, mat.tocsr())  # 转为 csr 格式保存
        print(f"[Write] {p}  shape={mat.shape}, nnz={mat.nnz}")

    meta_path = os.path.join(out_dir, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[Write] {meta_path}")


# =========================================================
# 主流程
# =========================================================
def main():
    raw_nodes, raw_edges = load_kg_json(INPUT_JSON)

    # 实体索引
    node_id2idx, idx2node, n_items = build_entity_index(raw_nodes)

    # 三元组
    triplets, rel_name2id = build_triplets(raw_edges, node_id2idx)

    # 用户索引(真实)
    user_id2idx, idx2user_id, builder_set, reviewer_set = build_user_index(raw_nodes)

    # 真实交互
    real_inter = extract_real_interactions(raw_nodes, node_id2idx, user_id2idx, builder_set, reviewer_set)

    # 邻接 + 仿真用户
    adj = build_neighbor_index(triplets, n_items)
    sim_user_idxs = generate_simulated_users(len(user_id2idx))
    n_users = len(user_id2idx) + len(sim_user_idxs)

    # 浏览日志
    browse_logs = generate_browse_logs(real_inter, sim_user_idxs, user_id2idx, builder_set, reviewer_set, adj, n_items, idx2node)

    # 合并 + 时序切分
    train, val, test = merge_and_split(real_inter, browse_logs, n_users)

    # 验证:test 用户必须在 train 里出现过(否则评估时该用户冷启动,DiffKG 主路径无意义)
    train_users = {p[0] for p in train}
    test_only_users = {p[0] for p in test} - train_users
    if test_only_users:
        print(f"[Warn] {len(test_only_users)} 个测试用户在训练集里没出现," f"会被 DiffKG 评估忽略(适合放到冷启动专项评测里)")

    # 转 coo
    trn = to_coo(train, n_users, n_items)
    val_m = to_coo(val, n_users, n_items)
    tst = to_coo(test, n_users, n_items)

    # 元数据
    meta = {
        "n_users": n_users,
        "n_real_users": len(user_id2idx),
        "n_simulated_users": len(sim_user_idxs),
        "n_items": n_items,
        "n_entities": n_items,  # 物品=实体
        "n_relations_after_merge": len(rel_name2id),
        "rel_name2id": rel_name2id,
        "real_user_id2idx": user_id2idx,
        "real_user_roles": {"builders": sorted(list(builder_set), key=int), "reviewers": sorted(list(reviewer_set), key=int)},
        "split": {"train_size": int(trn.nnz), "val_size": int(val_m.nnz), "test_size": int(tst.nnz), "val_cutoff": SPLIT_VAL_DATE, "test_cutoff": SPLIT_TEST_DATE},
        "weights": {"create": W_CREATE, "edit": W_EDIT, "approve": W_APPROVE, "browse_real": W_BROWSE_REAL, "browse_sim": W_BROWSE_SIM},
        "decay_by_hops": DECAY_BY_HOPS,
        "browse_per_user_range": BROWSE_PER_USER_RANGE,
    }

    write_outputs(OUT_DIR, triplets, trn, val_m, tst, meta)

    # 打印最终摘要
    print("\n" + "=" * 60)
    print("最终数据集摘要")
    print("=" * 60)
    print(f"  用户数(真实+仿真): {n_users} ({len(user_id2idx)} + {len(sim_user_idxs)})")
    print(f"  物品/实体数:        {n_items}")
    print(f"  KG 三元组数:        {len(triplets)}")
    print(f"  关系类型(合并后): {len(rel_name2id)}: {list(rel_name2id.keys())}")
    print(f"  Train / Val / Test 交互数: {trn.nnz} / {val_m.nnz} / {tst.nnz}")
    print(f"  覆盖率:             " f"训练用户 {len({p[0] for p in train})}, " f"测试用户 {len({p[0] for p in test})}")


if __name__ == "__main__":
    main()

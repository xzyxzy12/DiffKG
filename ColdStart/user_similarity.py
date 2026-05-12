"""
ColdStart/user_similarity.py

基于训练集 user-item 交互构建 user-user 相似度图。
支持两种相似度:
- jaccard: |A ∩ B| / |A ∪ B|     —— 适合稀疏二值数据
- cosine:  A·B / (||A|| ||B||)    —— 标准协同过滤相似度

输出每个用户的 top-k 相似邻居索引 + 权重,后续被 profile_init.py 用来
对冷启动用户做 embedding 加权填充。
"""

import numpy as np
import scipy.sparse as sp
import torch


def build_user_user_similarity(trnMat: sp.coo_matrix, top_k: int = 10, metric: str = "jaccard", min_overlap: int = 1):
    """
    构建 user-user 相似度的稀疏 top-k 矩阵。

    Args:
        trnMat: 训练集 user-item 矩阵 (n_users, n_items),scipy.sparse
        top_k:  每个用户保留的相似邻居数
        metric: 'jaccard' 或 'cosine'
        min_overlap: 至少共享多少个 item 才算有效邻居(过滤偶然重合)

    Returns:
        sim_indices: (n_users, top_k)  每个用户的 top-k 邻居 user_idx, 不足填 -1
        sim_weights: (n_users, top_k)  对应的相似度权重(已归一化,行求和=1),不足位置=0
    """
    csr = trnMat.tocsr()
    n_users = csr.shape[0]

    # 二值化(交互过即 1)
    csr_bin = (csr > 0).astype(np.float32)

    # 用户交互向量的范数(cosine 用)/ 交互数(jaccard 用)
    user_count = np.asarray(csr_bin.sum(axis=1)).flatten()  # 每用户交互数

    if metric == "cosine":
        # 行归一化后内积 = 余弦相似度
        norms = np.sqrt(user_count)
        norms[norms == 0] = 1.0  # 避免除零
        # 缩放每行
        diag = sp.diags(1.0 / norms)
        csr_norm = diag @ csr_bin
        sim = (csr_norm @ csr_norm.T).toarray()  # (n_users, n_users)
    elif metric == "jaccard":
        # |A ∩ B| 用稀疏内积
        intersect = (csr_bin @ csr_bin.T).toarray()  # (n_users, n_users)
        # |A ∪ B| = |A| + |B| - |A ∩ B|
        sums = user_count.reshape(-1, 1) + user_count.reshape(1, -1)
        union = sums - intersect
        union[union == 0] = 1.0
        sim = intersect / union
        # 强制对角线 = 0,避免选到自己
        np.fill_diagonal(sim, 0.0)
        # 加 min_overlap 过滤:只有共现 >= min_overlap 的才算邻居
        sim = np.where(intersect >= min_overlap, sim, 0.0)
    else:
        raise ValueError(f"Unknown metric: {metric}")

    np.fill_diagonal(sim, 0.0)

    # 每用户取 top_k
    sim_indices = np.full((n_users, top_k), -1, dtype=np.int64)
    sim_weights = np.zeros((n_users, top_k), dtype=np.float32)

    for u in range(n_users):
        row = sim[u]
        # 取 top_k(可能不足 top_k)
        if row.max() == 0:
            continue
        top_idx = np.argpartition(-row, min(top_k, n_users - 1))[:top_k]
        top_idx = top_idx[np.argsort(-row[top_idx])]
        # 过滤掉相似度=0 的
        valid = row[top_idx] > 0
        top_idx = top_idx[valid]
        if len(top_idx) == 0:
            continue
        sim_indices[u, : len(top_idx)] = top_idx
        w = row[top_idx]
        # 行内归一化(softmax-like:这里直接归一化为概率)
        w = w / w.sum()
        sim_weights[u, : len(w)] = w

    return sim_indices, sim_weights


def detect_cold_users(trnMat: sp.coo_matrix, threshold: int = 5):
    """
    返回一个布尔数组 (n_users,):True 表示该用户为冷启动(交互数 < threshold)
    """
    csr = trnMat.tocsr()
    inter_count = np.asarray((csr > 0).sum(axis=1)).flatten()
    is_cold = inter_count < threshold
    return is_cold, inter_count


def to_torch(sim_indices: np.ndarray, sim_weights: np.ndarray, device: str = "cuda"):
    """转 torch tensor 并移到 GPU,方便训练时直接用"""
    return (torch.from_numpy(sim_indices).long().to(device), torch.from_numpy(sim_weights).float().to(device))

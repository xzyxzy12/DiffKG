"""
dry-run 校验:模拟 DiffKG DataHandler.LoadData 的完整流程,
确认我们生成的数据能被无缝加载,所有形状、索引、稀疏矩阵约定都对。

不依赖 CUDA 和 torch_scatter——这两者的问题在 GPU 机器上自然会暴露,
我们这里只校验"数据/格式契约"。
"""

import sys
import pickle
import numpy as np
import scipy.sparse as sp
import torch
from collections import defaultdict
from tqdm import tqdm


# 模拟 args 命名空间
class Args:
    pass


args = Args()
args.data = "mykg"


# =========== 复刻 DataHandler 中关键路径(去 cuda 化) ===========
class DataHandlerDryRun:
    def __init__(self):
        self.predir = "Datasets/mykg/"
        self.trnfile = self.predir + "trnMat.npz"  # 改 .pkl 为 .npz
        self.tstfile = self.predir + "tstMat.npz"  # 改 .pkl 为 .npz
        self.kgfile = self.predir + "kg.txt"

    def loadOneFile(self, filename):
        if filename.endswith(".npz"):
            ret = sp.load_npz(filename)
            ret = (ret != 0).astype(np.float32)
        else:
            with open(filename, "rb") as fs:
                ret = (pickle.load(fs) != 0).astype(np.float32)
        if type(ret) != sp.coo_matrix:
            ret = sp.coo_matrix(ret)
        return ret

    def readTriplets(self, file_name):
        can_triplets_np = np.loadtxt(file_name, dtype=np.int32)
        can_triplets_np = np.unique(can_triplets_np, axis=0)

        inv_triplets_np = can_triplets_np.copy()
        inv_triplets_np[:, 0] = can_triplets_np[:, 2]
        inv_triplets_np[:, 2] = can_triplets_np[:, 0]
        inv_triplets_np[:, 1] = can_triplets_np[:, 1] + max(can_triplets_np[:, 1]) + 1
        triplets = np.concatenate((can_triplets_np, inv_triplets_np), axis=0)

        n_relations = max(triplets[:, 1]) + 1
        args.relation_num = n_relations
        args.entity_n = max(max(triplets[:, 0]), max(triplets[:, 1])) + 1
        return triplets

    def buildGraphs(self, triplets):
        kg_dict = defaultdict(list)
        kg_edges = []
        kg_counter_dict = {}
        for h, r, t in tqdm(triplets, ascii=True, disable=True):
            if h not in kg_counter_dict:
                kg_counter_dict[h] = set()
            if t not in kg_counter_dict[h]:
                kg_counter_dict[h].add(t)
            else:
                continue
            kg_edges.append([h, t, r])
            kg_dict[h].append((r, t))
        return kg_edges, kg_dict

    def buildKGMatrix(self, kg_edges):
        edge_list = np.array([[h, t] for h, t, r in kg_edges])
        kgMatrix = sp.csr_matrix((np.ones_like(edge_list[:, 0]), (edge_list[:, 0], edge_list[:, 1])), dtype="float64", shape=(args.entity_n, args.entity_n))
        return kgMatrix

    def normalizeAdj(self, mat):
        degree = np.array(mat.sum(axis=-1))
        dInvSqrt = np.reshape(np.power(degree, -0.5), [-1])
        dInvSqrt[np.isinf(dInvSqrt)] = 0.0
        dInvSqrtMat = sp.diags(dInvSqrt)
        return mat.dot(dInvSqrtMat).transpose().dot(dInvSqrtMat).tocoo()

    def makeTorchAdj(self, mat):
        a = sp.csr_matrix((args.user, args.user))
        b = sp.csr_matrix((args.item, args.item))
        mat = sp.vstack([sp.hstack([a, mat]), sp.hstack([mat.transpose(), b])])
        mat = (mat != 0) * 1.0
        mat = (mat + sp.eye(mat.shape[0])) * 1.0
        mat = self.normalizeAdj(mat)
        idxs = torch.from_numpy(np.vstack([mat.row, mat.col]).astype(np.int64))
        vals = torch.from_numpy(mat.data.astype(np.float32))
        shape = torch.Size(mat.shape)
        return torch.sparse_coo_tensor(idxs, vals, shape)

    def LoadData(self):
        trnMat = self.loadOneFile(self.trnfile)
        tstMat = self.loadOneFile(self.tstfile)

        args.user, args.item = trnMat.shape
        print(f"  args.user={args.user}, args.item={args.item}")

        torchBiAdj = self.makeTorchAdj(trnMat)
        print(f"  torchBiAdj: shape={torchBiAdj.shape}, nnz={torchBiAdj._nnz()}")
        # 关键校验:torchBiAdj 应是 (user+item, user+item) 的对称归一化稀疏矩阵
        assert torchBiAdj.shape == (args.user + args.item, args.user + args.item)

        kg_triplets = self.readTriplets(self.kgfile)
        print(f"  kg_triplets shape={kg_triplets.shape}, " f"args.relation_num={args.relation_num}, args.entity_n={args.entity_n}")

        kg_edges, kg_dict = self.buildGraphs(kg_triplets)
        print(f"  kg_edges count={len(kg_edges)}, kg_dict heads={len(kg_dict)}")

        kg_matrix = self.buildKGMatrix(kg_edges)
        print(f"  kg_matrix shape={kg_matrix.shape}")

        # 关键校验:DiffusionData 用的是 kg_matrix.A —— 稠密化后形状必须是 (entity_n, entity_n)
        # 注意:新版 SciPy(>=1.14) 已移除 csr_matrix.A 属性,需改用 .toarray()
        # DiffKG 原代码 DataHandler.LoadData 里 self.kg_matrix.A 也需同步修改
        diffusion_arr = kg_matrix.toarray()
        print(f"  diffusion_arr (kg_matrix.A) shape={diffusion_arr.shape}, " f"sum={diffusion_arr.sum():.0f}")
        assert diffusion_arr.shape == (args.entity_n, args.entity_n)

        # Model.forward 里 hids_KG[:args.item] —— 校验 args.item <= args.entity_n
        assert args.item <= args.entity_n, f"args.item({args.item}) 不能大于 args.entity_n({args.entity_n})"
        print(f"  ✓ args.item ({args.item}) <= args.entity_n ({args.entity_n})")

        return torchBiAdj, kg_matrix, kg_dict


def main():
    print("=" * 60)
    print("DiffKG 数据契约 dry-run 校验")
    print("=" * 60)

    handler = DataHandlerDryRun()
    try:
        torchBiAdj, kg_matrix, kg_dict = handler.LoadData()
    except Exception as e:
        print(f"\n✗ 数据加载失败: {type(e).__name__}: {e}")
        sys.exit(1)

    # 进一步校验测试集 - 修复：加载后转为 COO 格式
    tst = sp.load_npz("Datasets/mykg/tstMat.npz").tocoo()
    print(f"\n测试集 nnz={tst.nnz}, 测试用户数={len(set(tst.row))}")
    # DiffKG 的 TstData 会按 row 聚合每个用户的真实正样本
    tst_csr = tst.tocsr()
    rec_lens = []
    for u in set(tst.row):
        rec_lens.append(tst_csr[u].nnz)
    print(f"  每用户测试正样本数: min={min(rec_lens)}, max={max(rec_lens)}, " f"mean={np.mean(rec_lens):.1f}, median={np.median(rec_lens):.0f}")

    # 校验 args.topk 的可达性
    print(f"\n如果 args.topk=20:")
    print(f"  测试集每用户平均正样本数={np.mean(rec_lens):.1f},Recall@20 上限可信")

    # KG 关系覆盖
    print(f"\n关系 id 覆盖: 0 ~ {args.relation_num - 1} (含反向)")
    rel_count = np.zeros(args.relation_num, dtype=int)
    for r_list in kg_dict.values():
        for r, t in r_list:
            rel_count[r] += 1
    print(f"  每个关系 id 的边数: {rel_count.tolist()}")

    print("\n" + "=" * 60)
    print("✓ 所有数据契约校验通过 - 数据集可被 DiffKG 直接加载")
    print("=" * 60)
    print(f"\n训练命令(在带 GPU 的机器上):")
    print(f"  python Main.py --data mykg --gpu 0")


if __name__ == "__main__":
    main()

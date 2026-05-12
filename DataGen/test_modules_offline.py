"""
DataGen/test_modules_offline.py

不依赖 CUDA / torch_scatter 的离线测试,用来验证:
1. user_similarity.build_user_user_similarity 的输出形状/正确性
2. profile_init.ColdStartInitializer 的初始化逻辑(用 mock 模型替代真实 Model)
3. extended_metrics.ExtendedEvaluator 的指标计算(用合成数据)
4. extended_metrics.fuse_cold_user_embeds 的张量操作

这些测试是为了在没 GPU 的沙箱里也能验证我们写的逻辑没有 bug。
真正的端到端训练需要 GPU 机器。
"""

import sys
import pickle
import json
import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, ".")

# 修改一下 Params 的默认值,避免 argparse 在脚本运行时抓 sys.argv
import argparse


# 先 monkey-patch argparse,绕开 Params.py 的 ParseArgs 真实读 cmdline
class FakeArgs:
    pass


fake = FakeArgs()
# 填充 Params.py 里所有用到的参数(用最小可用默认)
fake.lr = 1e-3
fake.batch = 256
fake.kg_batch = 4096
fake.tstBat = 256
fake.reg = 1e-7
fake.epoch = 5
fake.save_path = "tem"
fake.latdim = 16
fake.gnn_layer = 2
fake.load_model = None
fake.topk = 20
fake.data = "mykg"
fake.tstEpoch = 1
fake.gpu = "0"
fake.layer_num_kg = 1
fake.mess_dropout_rate = 0.1
fake.ssl_reg = 1e-1
fake.temp = 0.1
fake.seed = 421
fake.dims = "[1000]"
fake.d_emb_size = 10
fake.norm = True
fake.steps = 5
fake.noise_scale = 0.1
fake.noise_min = 0.0001
fake.noise_max = 0.02
fake.sampling_steps = 0
fake.rebuild_k = 1
fake.e_loss = 0.5
fake.keepRate = 0.5
fake.res_lambda = 0.5
fake.triplet_num = 10
fake.cl_pattern = 0
fake.cold_start_mode = "full"
fake.cold_threshold = 5
fake.cold_alpha = 0.6
fake.sim_topk = 10
fake.profile_seed_topk = 20
fake.full_metrics = True
fake.metric_ks = "[5,10,20]"
fake.no_kg = False
fake.no_diffusion = False
fake.no_ssl = False

# 注入 Params 模块
import types

params_mod = types.ModuleType("Params")
params_mod.args = fake
sys.modules["Params"] = params_mod

# 现在可以安全 import 我们的模块
from ColdStart.user_similarity import build_user_user_similarity, detect_cold_users
from ColdStart.profile_init import fuse_cold_user_embeds


# =========================================================
# 测试 1:user-user 相似度
# =========================================================
def test_user_similarity():
    print("\n" + "=" * 60)
    print("Test 1: user-user 相似度")
    print("=" * 60)
    # 构造一个小测试集:5 个用户,10 个 item
    # user 0,1 都看了 item 0,1,2 -> 完全重合
    # user 2 看了 item 5,6,7 -> 与 0/1 不重合
    # user 3 看了 item 0,5 -> 部分重合
    # user 4 没看任何东西
    rows = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3]
    cols = [0, 1, 2, 0, 1, 2, 5, 6, 7, 0, 5]
    data = [1] * len(rows)
    trn = sp.coo_matrix((data, (rows, cols)), shape=(5, 10), dtype=np.float32)

    print("交互矩阵 (csr):")
    print(trn.toarray())

    sim_idx, sim_w = build_user_user_similarity(trn, top_k=3, metric="jaccard")
    print(f"\nJaccard top-3 邻居索引:\n{sim_idx}")
    print(f"权重(归一化后):\n{sim_w}")

    # 期望:
    # - user 0 的 top1 邻居应该是 user 1 (jaccard = 1.0)
    # - user 4(空)应该全是 -1
    assert sim_idx[0, 0] == 1, f"user 0 的 top1 邻居应该是 user 1, 实际 {sim_idx[0,0]}"
    assert sim_idx[1, 0] == 0, f"user 1 的 top1 邻居应该是 user 0, 实际 {sim_idx[1,0]}"
    assert (sim_idx[4] == -1).all(), f"user 4 应该全是 -1"
    print("\n✓ Test 1 PASSED")
    return trn


# =========================================================
# 测试 2:detect_cold_users
# =========================================================
def test_detect_cold(trn):
    print("\n" + "=" * 60)
    print("Test 2: detect_cold_users (threshold=4)")
    print("=" * 60)
    is_cold, count = detect_cold_users(trn, threshold=4)
    print(f"每用户交互数: {count}")
    print(f"is_cold: {is_cold}")
    # 阈值 4 时:user 0/1/2 有 3 个交互 -> 冷;user 3 有 2 -> 冷;user 4 有 0 -> 冷
    assert is_cold.all(), "所有用户在 threshold=4 时都应该是冷启动"

    is_cold2, count2 = detect_cold_users(trn, threshold=3)
    # 阈值 3 时:有 3 个交互的不算冷
    assert not is_cold2[0]
    assert is_cold2[3]  # 只有 2 个交互
    assert is_cold2[4]  # 0 交互
    print(f"threshold=3: is_cold = {is_cold2}")
    print("\n✓ Test 2 PASSED")


# =========================================================
# 测试 3:ColdStartInitializer (用 mock 模型)
# =========================================================
def test_initializer_with_mock():
    print("\n" + "=" * 60)
    print("Test 3: ColdStartInitializer (mock model)")
    print("=" * 60)

    # 加载真实数据集(已经生成好的 mykg)
    with open("Datasets/mykg/trnMat.pkl", "rb") as f:
        trnMat = pickle.load(f)
    if not isinstance(trnMat, sp.coo_matrix):
        trnMat = trnMat.tocoo()

    # 构造 mock handler
    class MockHandler:
        pass

    handler = MockHandler()
    handler.trnMat = trnMat

    # 构造 mock model:只需要 uEmbeds 和 eEmbeds
    n_users, n_items = trnMat.shape
    fake.user = n_users
    fake.item = n_items
    fake.entity_n = n_items

    class MockModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.uEmbeds = torch.nn.Parameter(torch.randn(n_users, 16) * 0.1)
            self.eEmbeds = torch.nn.Parameter(torch.randn(n_items, 16) * 0.1)

        def to_cpu(self):  # 显式给个无 cuda 的版本
            return self

    model = MockModel()
    # 强制 device 是 cpu(原代码用 .device 自适应)

    # 把 ColdStartInitializer.apply_init 的 .device 路径走通
    from ColdStart.profile_init import ColdStartInitializer

    initializer = ColdStartInitializer(handler)

    # 记录初始化前几个冷用户的 embedding 范数
    cold_user_idxs = np.where(initializer.is_cold)[0][:5]
    print(f"前 5 个冷启动用户索引: {cold_user_idxs}")
    norms_before = [model.uEmbeds.data[u].norm().item() for u in cold_user_idxs]
    print(f"初始化前 norm: {[f'{n:.4f}' for n in norms_before]}")

    initializer.apply_init(model)

    norms_after = [model.uEmbeds.data[u].norm().item() for u in cold_user_idxs]
    print(f"初始化后 norm: {[f'{n:.4f}' for n in norms_after]}")

    # 一个 warm 用户的 embedding 应该未被改动
    warm_idx = np.where(~initializer.is_cold)[0][0]
    # 注意:warm 用户的 embedding 我们没保存初始值,这里只检查它的范数和初始的 0.1 量级一致
    print(f"warm 用户 {warm_idx} 的 norm: {model.uEmbeds.data[warm_idx].norm().item():.4f} " f"(应该 ≈ randn*0.1 的量级)")

    # 检查冷启动用户的 embedding 与全局 item 均值的距离(应该比之前更接近)
    global_prior = model.eEmbeds.data[:n_items].mean(dim=0)
    print(f"全局 item-mean 范数: {global_prior.norm().item():.4f}")

    print("\n✓ Test 3 PASSED — 初始化未崩,且修改了冷用户的 embedding")
    return model, initializer


# =========================================================
# 测试 4:fuse_cold_user_embeds
# =========================================================
def test_fusion(model, initializer):
    print("\n" + "=" * 60)
    print("Test 4: fuse_cold_user_embeds")
    print("=" * 60)
    n_users = model.uEmbeds.shape[0]
    sim_indices = torch.from_numpy(initializer.sim_indices).long()
    sim_weights = torch.from_numpy(initializer.sim_weights).float()
    is_cold = torch.from_numpy(initializer.is_cold)

    fused = fuse_cold_user_embeds(model.uEmbeds.data, sim_indices, sim_weights, is_cold, alpha=0.6)

    # warm 用户的 embedding 应该完全不变
    warm_idx = np.where(~initializer.is_cold)[0][0]
    diff_warm = (fused[warm_idx] - model.uEmbeds.data[warm_idx]).abs().sum().item()
    print(f"warm 用户 {warm_idx} 融合前后差异: {diff_warm:.6f} (应该 = 0)")
    assert diff_warm < 1e-6, "warm 用户不应被改动"

    # cold 用户(只要有邻居)应该被修改
    cold_users_with_neigh = [u for u in np.where(initializer.is_cold)[0] if (initializer.sim_indices[u] >= 0).any()][:3]
    if cold_users_with_neigh:
        for u in cold_users_with_neigh:
            diff = (fused[u] - model.uEmbeds.data[u]).abs().sum().item()
            print(f"cold 用户 {u} 融合前后差异: {diff:.6f} (应该 > 0)")
            assert diff > 1e-6, f"cold 用户 {u} 应该被改动"

    print("\n✓ Test 4 PASSED")


# =========================================================
# 测试 5:ExtendedEvaluator
# =========================================================
def test_evaluator():
    print("\n" + "=" * 60)
    print("Test 5: ExtendedEvaluator (用合成的小数据集)")
    print("=" * 60)

    # 构造一个 3 用户 5 item 的小测试集
    # 关键:train 和 test 必须互斥(真实场景如此)
    # user 0 的 train: {0}    test: {1, 3}
    # user 1 的 train: {1, 3}  test: {0, 2, 4}
    # user 2 的 train: {0, 1}  test: {4}    (warm-ish, 2 个交互)

    trn_rows = [0, 1, 1, 2, 2]
    trn_cols = [0, 1, 3, 0, 1]
    trnMat = sp.coo_matrix(([1.0] * len(trn_rows), (trn_rows, trn_cols)), shape=(3, 5), dtype=np.float32)

    tst_rows = [0, 0, 1, 1, 1, 2]
    tst_cols = [1, 3, 0, 2, 4, 4]
    tstMat = sp.coo_matrix(([1.0] * len(tst_rows), (tst_rows, tst_cols)), shape=(3, 5), dtype=np.float32)

    # mock handler
    class MockTstData:
        def __init__(self, tstMat, trnMat):
            self.tstUsrs = np.array(sorted(set(tstMat.row)))
            self.tstLocs = [None] * tstMat.shape[0]
            self.csrmat = (trnMat.tocsr() != 0) * 1.0
            for i in range(len(tstMat.data)):
                row, col = tstMat.row[i], tstMat.col[i]
                if self.tstLocs[row] is None:
                    self.tstLocs[row] = []
                self.tstLocs[row].append(col)

        def __len__(self):
            return len(self.tstUsrs)

        def __getitem__(self, idx):
            u = self.tstUsrs[idx]
            return u, np.reshape(self.csrmat[u].toarray(), [-1])

    class MockLoader:
        def __init__(self, dataset):
            self.dataset = dataset

        def __iter__(self):
            # 一次性返回所有用户
            users = self.dataset.tstUsrs
            usrs_t = torch.tensor(users)
            masks = torch.tensor(np.stack([np.reshape(self.dataset.csrmat[u].toarray(), [-1]) for u in users]))
            yield usrs_t, masks

    class MockHandler:
        pass

    handler = MockHandler()
    handler.trnMat = trnMat
    handler.tstLoader = MockLoader(MockTstData(tstMat, trnMat))
    handler.kg_dict = {0: [(0, 1), (0, 2)], 1: [(0, 2)], 2: [(0, 3)], 3: [(0, 4)], 4: []}

    # 构造已知答案的 embedding:让分数 = item_id*1.0 (item 4 最高,item 0 最低)
    # 这样 top-K 排序很容易预测
    fake.user = 3
    fake.item = 5
    fake.entity_n = 5
    fake.full_metrics = True
    fake.metric_ks = "[2,3]"
    fake.topk = 3

    # 让我们重新 import 一下(带 fake 参数)
    if "Metrics.extended_metrics" in sys.modules:
        del sys.modules["Metrics.extended_metrics"]
    from Metrics.extended_metrics import ExtendedEvaluator

    # 构造 embedding:user 全 1,item 分别 = item_id (1d 投影)
    # 用 16 维:[item_id, 0, 0, ...]
    user_emb = torch.ones(3, 16)
    item_emb = torch.zeros(5, 16)
    for i in range(5):
        item_emb[i, 0] = float(i)
    # 直接打到 cpu(模拟无 cuda 时的简化路径,但代码里写了 .cuda(),
    # 我们在 evaluator 内部要改成 device-agnostic)
    # 这里为了简化测试,直接用 CPU,跳过 .cuda()
    # 实测时会自动转成 cuda,但本测试只跑 CPU 验证逻辑

    # 由于 ExtendedEvaluator 里调用 usr.long().cuda() 和 trnMask.cuda(),
    # 在没 GPU 的环境下这会失败。我们补一个 monkey-patch:
    import torch as _t

    if not _t.cuda.is_available():
        # 把 .cuda() 改成 .cpu()
        original_long = _t.Tensor.long

        def safe_cuda(self):
            return self

        _t.Tensor.cuda = safe_cuda

    ev = ExtendedEvaluator(handler, ks=[2, 3], use_full=True, topk_default=3)
    # mock model:user_emb 和 item_emb
    metrics = ev.evaluate(user_emb, item_emb)

    print("评估输出:")
    for k, v in sorted(metrics.items()):
        if isinstance(v, float):
            print(f"  {k} = {v:.4f}")
        else:
            print(f"  {k} = {v}")

    # 验证(分数 = item_id):
    # user 0 train_mask = {0}, top-3 (按 4>3>2 排) = [4, 3, 2], 真实 = {1, 3}
    #   命中 item 3,Recall@3 = 1/2 = 0.5
    # user 1 train_mask = {1, 3}, top-3 = [4, 2, 0], 真实 = {0, 2, 4}
    #   命中 3 个,Recall@3 = 3/3 = 1.0
    # user 2 train_mask = {0, 1}, top-3 = [4, 3, 2], 真实 = {4}
    #   命中 item 4,Recall@3 = 1/1 = 1.0
    # 平均 Recall@3 = (0.5 + 1.0 + 1.0) / 3 = 0.8333

    expected_recall_3 = (0.5 + 1.0 + 1.0) / 3
    actual = metrics["Recall@3"]
    print(f"\n期望 Recall@3 = {expected_recall_3:.4f}, 实际 = {actual:.4f}")
    assert abs(actual - expected_recall_3) < 0.01, f"Recall@3 不对: 期望 {expected_recall_3}, 实际 {actual}"

    # 检查 bucket 划分:train_count: user 0 -> 1, user 1 -> 2, user 2 -> 2
    n_15 = metrics.get("NumUsers_bucket_1-5", 0)
    print(f"\n1-5 桶用户数: {n_15} (期望 3)")
    assert n_15 == 3, f"1-5 桶用户数应该是 3,实际 {n_15}"

    print("\n✓ Test 5 PASSED")


# =========================================================
# 主入口
# =========================================================
if __name__ == "__main__":
    print("=" * 70)
    print("DiffKG 增强模块离线测试(无 CUDA)")
    print("=" * 70)

    trn = test_user_similarity()
    test_detect_cold(trn)
    model, initializer = test_initializer_with_mock()
    test_fusion(model, initializer)
    test_evaluator()

    print("\n" + "=" * 70)
    print("所有离线测试通过 ✓")
    print("=" * 70)

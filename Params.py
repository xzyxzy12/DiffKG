"""
Params.py — DiffKG + 冷启动 + 扩展评估的统一参数。

在原 DiffKG 参数基础上,新增以下三组:
- 冷启动模块开关(--cold_start_mode 等)
- 扩展评估开关(--full_metrics)
- 消融实验开关(--no_kg, --no_diffusion, --no_ssl)
"""

import argparse


def ParseArgs():
    parser = argparse.ArgumentParser(description="DiffKG + ColdStart + ExtendedMetrics")

    # ============= 原 DiffKG 参数 =============
    parser.add_argument("--lr", default=1e-3, type=float, help="learning rate")
    parser.add_argument("--batch", default=1024, type=int, help="batch size")
    parser.add_argument("--kg_batch", default=4096, type=int, help="batch size for kg")
    parser.add_argument("--tstBat", default=1024, type=int, help="number of users in a testing batch")
    parser.add_argument("--reg", default=1e-7, type=float, help="weight decay regularizer")
    parser.add_argument("--epoch", default=25, type=int, help="number of epochs")
    parser.add_argument("--save_path", default="tem", help="file name to save model and training record")
    parser.add_argument("--latdim", default=64, type=int, help="embedding size")
    parser.add_argument("--gnn_layer", default=2, type=int, help="number of gnn layers")
    parser.add_argument("--load_model", default=None, help="model name to load")
    parser.add_argument("--topk", default=20, type=int, help="K of top K")
    parser.add_argument("--data", default="mykg", type=str, help="name of dataset")
    parser.add_argument("--tstEpoch", default=1, type=int, help="number of epoch to test while training")
    parser.add_argument("--gpu", default="0", type=str, help="indicates which gpu to use")
    parser.add_argument("--layer_num_kg", default=1, type=int)
    parser.add_argument("--mess_dropout_rate", default=0.1, type=float)
    parser.add_argument("--ssl_reg", default=1e-1, type=float, help="weight for contrastive learning")
    parser.add_argument("--temp", default=0.1, type=float, help="temperature in contrastive learning")
    parser.add_argument("--seed", type=int, default=421, help="random seed")

    parser.add_argument("--dims", type=str, default="[1000]")
    parser.add_argument("--d_emb_size", type=int, default=10)
    parser.add_argument("--norm", type=bool, default=True)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--noise_scale", type=float, default=0.1)
    parser.add_argument("--noise_min", type=float, default=0.0001)
    parser.add_argument("--noise_max", type=float, default=0.02)
    parser.add_argument("--sampling_steps", type=int, default=0)

    parser.add_argument("--rebuild_k", type=int, default=1)
    parser.add_argument("--e_loss", type=float, default=0.5)

    parser.add_argument("--keepRate", type=float, default=0.5)
    parser.add_argument("--res_lambda", type=float, default=0.5)
    parser.add_argument("--triplet_num", type=int, default=10)
    parser.add_argument("--cl_pattern", type=int, default=0)

    # ============= 新增:冷启动 =============
    # off  : 不做冷启动,完全按 DiffKG 原流程
    # init : 仅在用户 embedding 初始化时用画像 + 相似度,后续训练正常
    # full : init + 推理时对低交互用户做相似度加权融合
    parser.add_argument("--cold_start_mode", type=str, default="off", choices=["off", "init", "full"], help="冷启动策略: off 关闭 / init 仅初始化 / full 初始化+推理融合")
    parser.add_argument("--cold_threshold", type=int, default=5, help="低于此交互数的用户视为冷启动")
    parser.add_argument("--cold_alpha", type=float, default=0.6, help="冷启动时,自身embedding 与 相似用户加权 的混合系数:" "final = alpha * self + (1-alpha) * weighted_neighbors")
    parser.add_argument("--sim_topk", type=int, default=10, help="user-user 相似度图保留的 top-k 邻居数")
    parser.add_argument("--profile_seed_topk", type=int, default=20, help="冷启动用户从画像最相似的 K 个种子节点初始化")

    # ============= 新增:扩展评估 =============
    parser.add_argument("--full_metrics", action="store_true", help="启用 HR/MRR/Coverage/ILD + 按交互数分桶的细分评估")
    parser.add_argument("--metric_ks", type=str, default="[5,10,20]", help="评估的 K 列表,JSON-like 字符串")

    # ============= 新增:消融开关(用于对比实验)=============
    parser.add_argument("--no_kg", action="store_true", help="关闭 KG(RGAT 输出全 0,只剩 LightGCN)")
    parser.add_argument("--no_diffusion", action="store_true", help="关闭扩散去噪,直接用原始 KG")
    parser.add_argument("--no_ssl", action="store_true", help="关闭对比学习损失")

    return parser.parse_args()


args = ParseArgs()

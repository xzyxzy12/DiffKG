# DiffKG + ColdStart + ExtendedMetrics

在 DiffKG([Jiang et al., WSDM 2024](https://arxiv.org/abs/2312.16890))基础上集成的:

- **(a) 冷启动模块**:画像引导初始化 + user-user 相似度加权融合
- **(c) 兼容性补丁**:适配新版 SciPy + 自制数据集 mykg
- **(d) 扩展评估**:Recall/NDCG/HR/MRR @多个 K + Coverage + ILD + 按交互数分桶

## 目录结构

```
diffkg_project/
├── Main.py                         主流程(集成冷启动+扩展评估+消融开关)
├── Model.py                        DiffKG 主模型(支持 --no_kg 消融)
├── DataHandler.py                  数据加载(已打 .A→.toarray() 补丁、加 mykg 分支)
├── Params.py                       参数定义(原 + 新增冷启动/评估/消融三组)
├── Utils/
│   ├── TimeLogger.py
│   └── Utils.py                    损失函数/对比学习
├── ColdStart/
│   ├── user_similarity.py          user-user Jaccard/Cosine 相似度
│   └── profile_init.py             冷启动初始化器 + 推理时融合函数
├── Metrics/
│   └── extended_metrics.py         扩展评估器
├── DataGen/
│   ├── convert_my_kg.py            17.json → mykg 数据集
│   ├── dryrun_validate.py          数据格式校验(无 GPU)
│   └── test_modules_offline.py     模块单元测试(无 GPU)
└── Datasets/
    ├── mykg/                       自制数据集(已生成)
    └── (mind|alibaba|lastfm)/      原数据集留给你自己放
```

## 环境

```bash
pip install torch torch_scatter scipy numpy tqdm
```

需要 CUDA(原 DiffKG 大量使用 `.cuda()` 调用)。建议 PyTorch ≥ 2.0,SciPy ≥ 1.12。

## 快速运行

### 1. baseline:跑公开数据集(需要数据放到 `Datasets/mind/` 等)

```bash
python Main.py --data mind --gpu 0 --epoch 25
```

### 2. 在自制数据集上跑 baseline(关闭冷启动,用原 DiffKG 行为)

```bash
python Main.py --data mykg --gpu 0 \
    --batch 256 --tstBat 256 \
    --triplet_num -1 \
    --epoch 50 --tstEpoch 5 \
    --cold_start_mode off
```

### 3. 在自制数据集上跑冷启动版本(推荐配置)

```bash
python Main.py --data mykg --gpu 0 \
    --batch 256 --tstBat 256 \
    --triplet_num -1 \
    --epoch 50 --tstEpoch 5 \
    --cold_start_mode full \
    --cold_threshold 5 \
    --cold_alpha 0.6 \
    --sim_topk 10 \
    --full_metrics \
    --metric_ks "[5,10,20]"
```

输出会包含:

- `Recall@5/10/20`、`NDCG@5/10/20`、`HR@5/10/20`、`MRR@5/10/20`
- `Coverage@K`、`ILD@K`(多样性)
- 按训练交互数分桶的 `Recall@K_bucket_<0|1-5|6-20|21+>`(冷启动效果)

## 消融实验设计

下面四组实验**是论文/答辩的标准配置**。建议固定 seed 跑 3 次取均值:

| 实验  | 目的                   | 命令                                                   |
| ----- | ---------------------- | ------------------------------------------------------ |
| **A** | DiffKG 原版            | `--cold_start_mode off --full_metrics`                 |
| **B** | + 冷启动 init          | `--cold_start_mode init --full_metrics`                |
| **C** | + 推理融合(完整冷启动) | `--cold_start_mode full --full_metrics`                |
| **D** | + 关闭 KG              | `--cold_start_mode full --no_kg --full_metrics`        |
| **E** | + 关闭扩散             | `--cold_start_mode full --no_diffusion --full_metrics` |
| **F** | + 关闭 SSL             | `--cold_start_mode full --no_ssl --full_metrics`       |

主指标对比看 `Recall@20` 和 `Recall@20_bucket_1-5`(后者直接反映冷启动效果)。

## 关键参数说明

### 冷启动相关

| 参数                  | 默认  | 含义                                            |
| --------------------- | ----- | ----------------------------------------------- |
| `--cold_start_mode`   | `off` | `off`/`init`/`full`,见上表                      |
| `--cold_threshold`    | `5`   | 训练交互数 < 此值视为冷启动                     |
| `--cold_alpha`        | `0.6` | 自身与邻居的混合系数 `α·self + (1-α)·neighbors` |
| `--sim_topk`          | `10`  | 每个用户保留多少相似邻居                        |
| `--profile_seed_topk` | `20`  | (预留)画像匹配的 top-K 种子节点数               |

### 评估相关

| 参数             | 默认          | 含义                                                   |
| ---------------- | ------------- | ------------------------------------------------------ |
| `--full_metrics` | `False`       | 开启则算 HR/MRR/Coverage/ILD/分桶,关闭只算 Recall/NDCG |
| `--metric_ks`    | `"[5,10,20]"` | 评估的 K 列表(JSON 风格)                               |
| `--topk`         | `20`          | 主跟踪指标的 K(决定 best_epoch 用哪个)                 |

### 消融开关

| 参数             | 含义                                    |
| ---------------- | --------------------------------------- |
| `--no_kg`        | 跳过 RGAT,直接用 eEmbeds(LightGCN-only) |
| `--no_diffusion` | 不训练扩散去噪,直接用原始 KG            |
| `--no_ssl`       | 关闭对比学习损失                        |

## 离线验证(无 GPU)

在动手训练前,先在本机跑这两个验证脚本确认环境 OK:

```bash
# 1. 校验 mykg 数据集与 DiffKG 格式契约
python DataGen/dryrun_validate.py

# 2. 单元测试冷启动 + 评估模块的逻辑
python DataGen/test_modules_offline.py
```

两个都应该输出 `所有...通过 ✓`。

## 算法原理简述

### 冷启动模块(三段式)

```
            训练交互数
              │
      ┌───────┼───────┐
      0      1-5      ≥5
      │       │       │
      ↓       ↓       ↓
  邻居池均值  α·自身   原 DiffKG
  或全局先验 + (1-α)   (warm path)
              ·邻居加权
              │
              ↓
         ColdStartInitializer
         (训练前一次性写入 uEmbeds)
```

`init` 模式只做初始化;`full` 模式在 testEpoch 之前再叠加一次"推理时融合"(对 cold 用户用相似邻居的 embedding 做加权平滑)。

### user-user 相似度

默认 Jaccard:`|A ∩ B| / |A ∪ B|`,稀疏二值数据下比 cosine 更稳定。

### 扩展评估

- **Recall/NDCG/HR/MRR**:标准定义;NDCG 用 `1/log2(rank+2)` 加权,以 `min(n_gt, K)` 个理想命中做归一化
- **Coverage**:推荐列表覆盖了多少 unique item / 总 item 数(系统多样性)
- **ILD** (Intra-List Diversity):用 KG 1-跳邻居的 Jaccard 相似度算,`1 - 平均 item-item 相似度`(单列表多样性)
- **Bucket**:按训练交互数 [0, 1-5, 6-20, 21+] 划分,每桶单独算 Recall@K / NDCG@K

## 已知问题与下一步

1. 当前自制数据集 110 用户中 **108 个 warm + 2 个 zero**,冷启动效果在这个数据集上**信号弱**(没什么 cold 用户可改)。建议:
    - 调整 `convert_my_kg.py` 减少每用户的浏览采样数(让更多用户落入冷启动桶);
    - 或专门构造一个"冷启动评估子集",故意把部分用户的训练交互裁剪到 < 5;
2. 浏览数据仍是仿真。**强烈建议接入真实埋点**;
3. `Coverage` 在小数据集上很容易 ≈ 1.0(item 池小、采样多),在 mykg 上可能不显著。在 MIND 等大数据集上更有意义。

## 引用

- DiffKG 原论文:Jiang, Yangqin, et al. "DiffKG: Knowledge Graph Diffusion Model for Recommendation." WSDM 2024.
- 冷启动模块 / 评估扩展 / mykg 数据集:本项目原创设计。

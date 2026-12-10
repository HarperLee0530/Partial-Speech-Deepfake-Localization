# PartialSpoof 原生 20 ms 语音伪造定位：统一新基线

本仓库当前只维护一套统一协议下的 PS 实验体系。旧于 2026-11-23 的实验记录、旧指标、旧权重和旧说明已从 `main` 清理；论文与报告只能使用 2026-11-23 之后建立的原生 20 ms 协议结果。

项目目录、结果入口和运行时依赖见 [PROJECT_MAP.md](PROJECT_MAP.md)；最终数字与可比性
边界见 [最终基线汇总](docs/FINAL_BASELINE_SUMMARY_ZH.md)。

## 1. 数据与评价协议

- TRAIN：`train_detector + train_edit`，6,345 条。
- DEV：2,484 条，只用于 epoch、阈值和轻量后处理器选择。
- EVAL：3,562 条，配置冻结后统一评价。
- 唯一细粒度真值为官方原生 20 ms 标签；内部方向为 `1=fake, 0=real`。
- 160 ms 辅助目标仅由同一份 20 ms 标签每八帧 `any(fake)` 派生。
- 不使用 LPS、`train_review`、历史 160 ms 细粒度标签或测试集调参。
- 冻结 WavLM-Base-Plus revision：
  `4c66d4806a428f2e922ccfa1a962776e232d487b`。

## 2. 新基线实验

### 特征与时间融合基线

| 名称 | 定义 | 入口 |
|---|---|---|
| M | LogMel 普通特征 | `ps20/baseline_model.py`, `configs/formal_5seed_baselines.json` |
| W0 | WavLM 第 6/9/12 层使用所有录音共享的层权重 | 同上 |
| G2 | WavLM 第 6/9/12 层逐 20 ms 动态层融合 | 同上 |

三组均使用 CNN-BiGRU，并保持相同数据、20 epoch、优化器、增强和 DEV 选模协议。
正式结果采用 seeds `666–670`。

### 多尺度路线

| 名称 | 定义 | 入口 |
|---|---|---|
| A | 20 ms Query 与 40/80/160 ms 特征；每个 20 ms 位置学习三个尺度权重 | `ps20/pilot_model.py::DynamicScaleWeighting` |
| B1 | 20 ms Query 分别对 40/80/160 ms Key/Value 做局部 Cross-Attention，并加入跨尺度细粒度相对时间位置偏置 CS-RPB | `ps20/pilot_model.py::LocalScaleCrossAttention(temporal_bias=True)` |

B1 现在是唯一的正式 Cross-Attention 路线。位置偏置按尺度、按头独立学习，
新增 280 个参数。配置见 `configs/csrpb_full.json`。

B1 已完成的三 seed 冻结 EVAL 结果：

| 指标 | B1 |
|---|---:|
| Event-F1@IoU0.5 | 74.1654 |
| Event Precision | 72.7125 |
| Event Recall | 75.7008 |
| 0–40 ms Recall | 69.9011 |
| 40–80 ms Recall | 69.6451 |
| 80–160 ms Recall | 73.8989 |
| Real-duration FPR | 6.5499 |

逐 seed Event-F1 和样本标准差见 `results/csrpb_full_20261125/`。

### REBR 边界修正

REBR 是冻结检测器上的事件边界残差修正器，不替换检测器。进入正式结论时必须
标明训练预测来源；当前完整实验使用同一检测器已见过的 Train 预测，因此属于
non-OOF，不能作为外部泛化证据。

B1+REBR 已完成 seeds 666–668。冻结 EVAL：

| 指标 | B1 R0 | B1+REBR R2 |
|---|---:|---:|
| Event-F1@IoU0.5 | 74.1654 | **74.7575** |
| Event-F1@IoU0.75 | 54.2951 | **55.8731** |
| Event-F1@IoU0.9 | 49.5667 | **51.1249** |
| Real-duration FPR | 6.5499 | **6.1070** |

逐 seed Event-F1 增益为 `+0.7725 / +0.2380 / +0.7659` 个百分点。入口为
`ps20/rebr.py` 和 `scripts/rebr_b1_full.sh`。

### PS → LPS 跨数据集评测

LPS reduced 5% 共 3,800 条，与 PS Train/Dev/Eval 的 UID 交集均为 0。使用冻结
PS 阈值时：

| 指标 | B1 | B1+REBR |
|---|---:|---:|
| Event-F1@IoU0.5 | 15.4095 | 15.6156 |
| Frame F1 | 60.7243 | 60.3441 |
| Real-duration FPR | 46.5703 | 45.7156 |
| 0–40 ms Recall | 0.0000 | 0.0000 |

这是明显的负向跨域结果，说明 PS 上学到的阈值和声学先验不能直接迁移到 LPS；
不能据此宣称可靠泛化。详细报告见 `reports/LPS_GENERALIZATION_20261125/`。

### LPS 内部重训练实验

另外按说话人和来源组隔离重新划分 LPS，并在目标域 Train/Dev/Test 上从头训练
G2、A、B0 和 B1。单 seed Test 结果：

| 方法 | Event-F1@0.5 | Real-duration FPR |
|---|---:|---:|
| G2-only | 70.5435 | 3.4528 |
| A | 66.5635 | 11.9316 |
| B0 | 68.2748 | 6.6197 |
| B1 | 68.0422 | 9.0946 |
| B1+REBR | 68.0422 | 9.0946 |

B1+REBR 在 DEV 上没有找到满足 5% FPR 且优于 B1 的修正 epoch，按预设规则回退
到 epoch 0。该实验只有一个 seed，且 LPS Test 不含 0–40 ms 事件，不能据此判断
短事件能力或普遍优越性。详细报告见
`reports/LPS_EXTERNAL_RETRAIN_20261126/`。

最终报告使用的全部指标、逐 seed 文件和来源索引集中在
`reports/COMPLETE_METRICS_20261130/`。原始音频、WavLM 权重和特征缓存仍不提交。

### 冻结模型的声学扰动鲁棒性

从完整 EVAL 固定抽取 300 条，对 W0、B1 和 B1+REBR 的 seed 666 checkpoint
统一评价 Clean、20/10 dB 白噪声和 128/64 kbps MP3：

| 条件 | W0 Event-F1 | B1 Event-F1 | B1+REBR Event-F1 |
|---|---:|---:|---:|
| Clean | 72.1327 | 73.7219 | 74.2035 |
| Noise 20 dB | 60.3129 | 61.7131 | 62.2798 |
| Noise 10 dB | 50.5112 | 46.5877 | 47.5000 |
| MP3 128 kbps | 72.6014 | 73.6950 | 74.1886 |
| MP3 64 kbps | 72.8261 | 72.8953 | 72.8210 |

20 dB 噪声下最终模型仍高于 W0；10 dB 噪声下 W0 反超，说明强噪声下自主模块的
鲁棒性仍不足。报告和完整指标见 `reports/ROBUSTNESS_20261130/`。该子集不能替代
完整 EVAL。

## 3. 规范结果目录

服务器结果统一保留在：

```text
results/baselines_20only/    # M, W0, G2
results/full_ab/             # A, B
results/csrpb_full_20261125  # B1
results/rebr_b1_full_20261125 # B1 + REBR
results/lps_generalization_20261125 # PS→LPS frozen evaluation
results/rebr_full/           # A/B + REBR
reports/COMPLETE_METRICS_20261130/ # 最终报告完整指标与来源索引
results/robustness_20261130/ # 声学扰动鲁棒性
results/native20_single_layer_comparison_20261210/ # 三层×两种后端、各三seed
```

`main` 只保留统一原生 20 ms 协议的正式结果。2026-11-23 之前的旧 pilot、旧 160 ms 指标和旧方法记录不再保留。

## 4. 运行入口

```bash
export PYTHONPATH="$PWD:$PWD/experiments/wavlm_ablation_ab_20261119/code"
python -m ps20.selftest
python -m ps20.rebr_selftest

# M / W0 / G2
bash scripts/baselines_train_eval.sh

# A / B
bash scripts/full_ab_build.sh
bash scripts/full_ab_train_all.sh
bash scripts/full_ab_eval.sh

# B1
bash scripts/run_csrpb_full.sh preflight
bash scripts/run_csrpb_full.sh train
bash scripts/run_csrpb_full.sh dev
bash scripts/run_csrpb_full.sh eval
bash scripts/run_csrpb_full.sh report

# REBR
bash scripts/rebr_b1_full.sh

# 声学扰动鲁棒性
bash scripts/run_robustness.sh

# 生成只包含代码、最终报告和 B1 权重的交付包
bash scripts/package_delivery.sh
```

原始音频、WavLM 权重和大型特征缓存不提交到 Git。

## 5. 论文数据口径与旧记录处理

- 论文、表格、图和统计检验只使用 2026-11-23 之后建立的原生 20 ms 协议结果。
- 11 月 23 日之前的旧 160 ms、旧 pilot、旧指标和旧模型记录已从 `main` 清理。
- 历史 Git commit 仍可用于审计，但不属于论文可引用数据，也不能与当前结果混算。
- `experiments/wavlm_ablation_ab_20261119/code/cnn_ps/` 是当前 W0/G2/A/B1/REBR 实际调用的运行时源码，因此保留；该目录下旧报告、旧权重和旧 160 ms 实验产物已删除。
- 最新三层对照见 `results/native20_single_layer_comparison_20261210/`。

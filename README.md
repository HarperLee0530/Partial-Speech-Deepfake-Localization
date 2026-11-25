# PartialSpoof 原生 20 ms 语音伪造定位：统一新基线

本仓库当前只维护一套统一协议下的 PS 实验体系。旧于 2026-11-23 的独立实验分支已
删除；历史报告和结果继续保留，但不再作为当前复现入口。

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
| B0 | 20 ms Query 分别对 40/80/160 ms Key/Value 做局部 Cross-Attention；无位置偏置 | `ps20/pilot_model.py::LocalScaleCrossAttention` |
| B1 | 与 B0 完全相同，仅加入跨尺度细粒度相对时间位置偏置 CS-RPB | 同一实现，`temporal_bias=True` |

B0/B1 使用完全相同的共同参数初始化、训练预算和 seed。B1 只新增 280 个位置偏置
参数。配置见 `configs/csrpb_full.json`。

已完成的三 seed 冻结 EVAL 结果：

| 指标 | B0 | B1 | B1−B0 |
|---|---:|---:|---:|
| Event-F1@IoU0.5 | 73.9108 | 74.1654 | +0.2546 |
| Event Precision | 72.2221 | 72.7125 | +0.4903 |
| Event Recall | 75.6833 | 75.7008 | +0.0175 |
| 0–40 ms Recall | 70.4968 | 69.9011 | −0.5957 |
| 40–80 ms Recall | 69.4550 | 69.6451 | +0.1901 |
| 80–160 ms Recall | 72.8113 | 73.8989 | +1.0875 |
| Real-duration FPR | 6.5720 | 6.5499 | −0.0220 |

逐 seed 的 B1−B0 Event-F1 为 `+0.1625 / +0.9504 / −0.3491` 个百分点，方向不一致，
因此当前证据只能说明 CS-RPB 在多 seed 均值上略高，不能宣称稳定优胜；同时
0–40 ms 平均召回略有下降。详见 `results/csrpb_full_20261125/`。

### REBR 边界修正

REBR 是冻结检测器上的事件边界残差修正器，不替换检测器。进入正式结论时必须
标明训练预测来源；当前完整实验使用同一检测器已见过的 Train 预测，因此属于
non-OOF，不能作为外部泛化证据。入口为 `ps20/rebr.py` 和 `scripts/rebr_full_ab.sh`。

## 3. 规范结果目录

服务器结果统一保留在：

```text
results/baselines_20only/    # M, W0, G2
results/full_ab/             # A, B
results/csrpb_full_20261125  # B0, B1
results/rebr_full/           # A/B + REBR
```

历史结果目录不删除、不覆盖，也不与新基线混合计算提升幅度。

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

# B0 / B1
bash scripts/run_csrpb_full.sh preflight
bash scripts/run_csrpb_full.sh train
bash scripts/run_csrpb_full.sh dev
bash scripts/run_csrpb_full.sh eval
bash scripts/run_csrpb_full.sh report

# REBR
bash scripts/rebr_full_ab.sh
```

原始音频、WavLM 权重和大型特征缓存不提交到 Git。

## 5. 旧实验处理规则

- 2026-11-23 之前的独立 GitHub 实验分支已删除。
- 历史结果、报告和权重不删除，不与新基线结果混合。
- `experiments/wavlm_ablation_ab_20261119/code/cnn_ps/` 不是旧实验残片，而是
  W0/G2/A/B0/B1/REBR 当前实际调用的运行时依赖，不能删除。
- 旧 README、旧数值和旧 160 ms 标签不能用于描述新基线。

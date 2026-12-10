# 项目目录说明

本仓库按当前正式基线、运行入口和原生 20 ms 协议结果组织。

## 当前正式代码

| 路径 | 内容 |
|---|---|
| `ps20/baseline_model.py` | M、W0、G2 纯特征基线 |
| `ps20/baseline_train.py` | 三组基线训练 |
| `ps20/baseline_evaluate.py` | 基线 DEV/EVAL 评价 |
| `ps20/pilot_model.py` | A 动态尺度加权、B1 局部交叉注意力与 CS-RPB |
| `ps20/pilot_train.py` | A/B1 训练和 DEV 选择 |
| `ps20/csrpb_checks.py` | B1 数学与运行时检查 |
| `ps20/rebr.py` | 冻结检测器上的 REBR 边界残差修正 |
| `salf/model.py` | G2 逐 20 ms 层融合与 CNN 主干连接 |

## 运行时依赖

`experiments/wavlm_ablation_ab_20261119/code/cnn_ps/` 虽然路径带有早期实验日期，
但其中保留的是当前正式主干实际调用的 CNN-BiGRU、WavLM 缓存、评价和损失实现。
它不属于可删除旧代码。

## 配置

| 文件 | 用途 |
|---|---|
| `configs/baselines_20only.json` | M/W0 基础配置 |
| `configs/formal_5seed_baselines.json` | M/W0/G2 五 seed |
| `configs/formal_5seed_ab.json` | A 五 seed，历史 B 对照 |
| `configs/csrpb_full.json` | 当前正式 B1 三 seed |
| `configs/baseline_registry.json` | 新基线统一注册表 |

## 结果与报告

| 路径 | 内容 |
|---|---|
| `reports/BASELINES_5SEED_20261125/` | M/W0/G2/A/历史 B 的五 seed 汇总 |
| `results/csrpb_full_20261125/` | 正式 B1 三 seed、DEV/EVAL、B1 权重与图 |
| `results/rebr_b1_full_20261125/` | 正式 B1+REBR 三 seed DEV/EVAL |
| `results/lps_generalization_20261125/` | PS→LPS 冻结跨数据集评测 |
| `reports/LPS_EXTERNAL_RETRAIN_20261126/` | LPS 内部重训练单 seed 指标与报告 |
| `reports/COMPLETE_METRICS_20261130/` | 最终报告全部指标、逐 seed 文件与来源索引 |
| `reports/ROBUSTNESS_20261130/` | W0/B1/B1+REBR 的 Clean、噪声与 MP3 鲁棒性指标 |
| `results/robustness_20261130/` | 300 条固定 EVAL 子集的逐条件、逐录音鲁棒性结果 |
| `results/full_ab/` | A/B 历史完整运行结果 |
| `results/rebr_full/` | REBR 完整结果；训练预测为 non-OOF |
| `reports/presentation/` | 同学 B、C 的中文方法说明和 PPT 文字 |
| `results/native20_single_layer_comparison_20261210/` | WavLM 单层 6/9/12 × CNN-BiGRU / adapter+boundary，各三 seed |

## 数据与权重

以下大文件不提交到普通 Git：

- 原始音频；
- WavLM-Base-Plus 官方权重；
- WavLM 三层特征缓存；
- 逐 epoch 训练状态；
- 全量逐录音中间数组。

数据和缓存必须按 `README.md` 中的数据审计和缓存步骤重新建立。

## 旧记录规则

- `main` 不再保留 2026-11-23 之前的旧 160 ms、旧 pilot、旧指标和旧模型记录。
- Git 历史只用于工程审计，不得作为论文数据来源。
- `experiments/wavlm_ablation_ab_20261119/code/cnn_ps/` 是运行时依赖，保留源码；其旧报告、权重和实验产物已删除。

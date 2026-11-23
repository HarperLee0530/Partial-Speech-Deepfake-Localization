# PartialSpoof 原生 20ms 语音伪造定位：当前正式方案

2026-11-24 将 **2026-11-23 完成的原生 20ms 实现**确定为当前正式方案：

**冻结 WavLM-Base-Plus → G2 逐位置层融合 → CNN-BiGRU → A 动态尺度权重 / B 局部交叉注意力 → 可选 REBR 事件边界修正。**

A、B 是并列对照路线。REBR 已完成开发集预实验，尚没有完整 EVAL 修正后成绩。正式入口为 `ps20/` 和 `scripts/full_ab_*.sh`，旧 `code/cnn_ps/main_method.py` 不再是当前入口。

## 数据与评价口径

本次切换同时纠正此前的数据/标签口径问题。当前训练和最终评价以**原生 20ms 标签**为准，不使用历史 160ms 标签文件替代细粒度真值。旧 README 和旧成绩中的标签描述不作为当前实验依据。

- TRAIN 6,345 / DEV 2,484 / EVAL 3,562 条录音。
- 官方标签 `1=real, 0=fake`；代码转换为 `1=fake, 0=real`。
- 40/80/160ms 是模型时间尺度。160ms 辅助目标由同一 20ms 标签每八帧 `any(fake)` 派生。
- 已完成 A/B 的损失权重：20ms BCE 1.0，主 160ms BCE 0，粗辅助 BCE 0.5，边界 BCE 0.1，一致性 0.05。
- DEV 上按真实时长 FPR≤5% 校准并选模，冻结 epoch 和阈值后评估 EVAL；5% 不保证测试集成立。
- 冻结官方 WavLM revision：`4c66d4806a428f2e922ccfa1a962776e232d487b`。

详见[数据审计](reports/PHASE1_DATA_AUDIT.md)与[11/23 实验说明](README_PS20_FULL_AB.md)。

## 当前完整 EVAL 结果（未加 REBR）

seed 666、667、668 的均值；除耗时外均为百分数。事件指标为 Event-F1@IoU0.5。

| 指标 | A 动态尺度权重 | B 局部交叉注意力 |
|---|---:|---:|
| Event-F1 | 73.4762 | 73.9108 |
| Event Precision | 71.6418 | 72.2221 |
| Event Recall | 75.4383 | 75.6833 |
| Frame F1 | 89.3952 | 89.4994 |
| 真实时长 FPR | 6.5297 | 6.5720 |
| 全真录音误报率 | 7.4886 | 8.2192 |
| 事件 F1 种子标准差 | 1.3221 | 0.5995 |
| 实验环境单录音推理耗时 | 6.321 ms | 7.423 ms |

B 平均事件 F1 略高；A 误报更低、计算更省。seed 666/667 偏向 B，seed 668 偏向 A，尚不能宣称跨种子稳定优胜。这里的标准差属于 EVAL；旧实验说明中“A 更稳定”不能泛化至 EVAL。

[完整 EVAL 报告](reports/FULL_AB_TEST_REPORT.md) · [DEV 报告](reports/FULL_AB_REPORT.md) · [测试审计](reports/FULL_AB_TEST_AUDIT.md) · [权重与逐种子结果](results/full_ab/)

## REBR 边界修正的当前状态

冻结 A/B 的 seed666 检测器，使用 800 条 train、200 条 dev。学习型 R2 的开发集事件 F1：

| 检测器 | 修正前 | 修正后 | 增益 |
|---|---:|---:|---:|
| A | 84.7502% | 85.3229% | +0.5727 个百分点 |
| B | 85.0033% | 86.0526% | +1.0493 个百分点 |

这是 **non-OOF、dev-only 预实验**，不能将 86.0526% 写为完整测试成绩，也不能将开发集增益直接加到上表 EVAL 数字。B 在 IoU0.75/0.9 下略降，边界精度并非全面提高。

[REBR 运行说明](REBR_README.md) · [详细报告](reports/REBR_PILOT_REPORT.md) · [修正器产物](results/rebr_pilot/)

## 运行与复现

在仓库根目录运行；Shell 脚本面向原 Linux/CUDA 实验环境，先按本机位置配置 `ROOT`、`PYTHON`、`DATA`、`CACHE`、`LABELS`、`AUDIO`，并检查脚本中的 WavLM 模型目录。原始音频和大型缓存不在仓库中。

```bash
export ROOT="$PWD"
export PYTHONPATH="$ROOT:$ROOT/experiments/wavlm_ablation_ab_20261119/code"
export CACHE="/path/to/new_ps20_cache"
export RUNS="$ROOT/results/full_ab_reproduction"
python -m ps20.selftest
python -m ps20.rebr_selftest
bash scripts/full_ab_build.sh
bash scripts/full_ab_train_all.sh
bash scripts/full_ab_eval.sh
# 可选：单独执行开发集边界修正预实验
bash scripts/rebr_pilot.sh
```

依赖参考保留的 [requirements](experiments/wavlm_ablation_ab_20261119/code/requirements.txt) 和 [WavLM requirements](experiments/wavlm_ablation_ab_20261119/code/requirements-wavlm.txt)。复现实验请设置新的输出目录，保留已发布的冻结结果。

`configs/baselines_20only.json` 是后续纯 20ms 损失基线配置，不属于上表已完成结果。`README_RUN.md` 保留了更早的 E0–E4 实验操作说明；当前 A/B 以本页和 `README_PS20_FULL_AB.md` 为入口。

## 历史对照与代码清理

- [切换前的主 README（原文保留）](README_BEFORE_PS20.md)
- [历史 11/17 实验说明](experiments/wavlm_multilayer_20261117/README.md)
- [历史 11/19 消融说明](experiments/wavlm_ablation_ab_20261119/README.md)
- [清理清单及依赖保留名单](docs/ps20_cleanup_20261124.json)

按项目决定删除 11/23 之前不再使用的旧代码；历史 README、报告、结果及权重保留供对照，不作为当前正式成绩。历史文档里的旧代码路径可能已失效，可在 Git 历史中查看对应版本。

`experiments/wavlm_ablation_ab_20261119/code/cnn_ps/` 中仍有部分文件：它们是 11/23 实现实际调用的模型、缓存和评价依赖，保留原路径与字节内容以避免改变实现和来源哈希。目录日期不表示它们可以删除。

11/23 发布分支漏带的 `salf/model.py` 已从 G2 发布分支补回。它与原训练协议记录的源码哈希不同；兼容性自检不等于训练源码逐字恢复，详见[依赖来源和复现限制](salf/README.md)。归档成绩和权重未修改。

当前 A/B 的粗窗口特征聚合是有效帧的算术平均，实际帧时长用于损失及指标；不能将其描述为严格按时长加权的特征池化。

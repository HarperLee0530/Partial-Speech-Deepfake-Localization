# 最终报告完整指标发布包

本目录集中保存最终报告使用的指标、逐 seed 结果、冻结配置和诊断文件。它不包含
原始音频、LPS/PS 标签数组、WavLM 权重或特征缓存。

## 目录内容

| 目录 | 内容 |
|---|---|
| `baselines_5seed/` | M、W0、G2、A 的五 seed DEV/EVAL 逐 seed 与均值方差 |
| `b1_csrpb/` | B1 三 seed 的 DEV/EVAL、逐 seed、时长分桶、注意力偏置、延迟和检查 |
| `b1_rebr/` | B1+REBR 三 seed 的 DEV/EVAL、R0/R1/R2、边界配对和回退统计 |
| `ps_to_lps_zero_shot/` | PS 冻结模型直接评价 LPS 的逐 seed 指标和报告 |
| `lps_internal_retrain/` | LPS 内部重新划分后 G2/A/B0/B1/B1+REBR 的 Test 指标 |
| `robustness/` | W0/B1/B1+REBR 在 Clean、噪声和 MP3 条件下的固定 300 条 EVAL 指标 |
| `FINAL_RESULTS.csv` | 最终报告关键数值的统一索引，保留来源文件相对路径 |

详细指标优先级如下：

1. 逐 seed CSV/JSON 是原始指标来源。
2. `*_summary.json` 和多 seed 汇总表是均值、样本标准差和 n 的来源。
3. 中文报告只用于阅读，不替代上述机器可读文件。

## 重要口径

- PS：Train/Dev/Eval 为 6,345/2,484/3,562 条，原生 20 ms 标签。
- B1 使用 seeds 666、667、668。
- M/W0/G2/A 使用 seeds 666–670；A/B1 同 seed 比较只取 666–668。
- B1+REBR 的训练预测来自检测器已经见过的 Train，明确为 `non-OOF`。
- PS→LPS 零样本评价复用 PS-Dev 冻结阈值，不进行 LPS 阈值调整。
- LPS 内部重训练按说话人和来源组隔离做 70%/15%/15% 重划分，只训练一个 seed。
- LPS Test 中 0–40 ms 事件为 0，40–80 ms 只有 7 个，不能用于判断短事件优势。
- LPS 的 B1+REBR 因 DEV 没有找到满足 FPR≤5% 的收益，回退到 epoch 0，因此与
  B1 指标相同。
- 鲁棒性实验固定使用 300 条 EVAL 录音，只用于扰动分析，不替代正式全量 EVAL。

## 完整性说明

`FINAL_RESULTS.csv` 收录最终报告中最常用的总体指标。每个实验的完整指标还包括
七档时长召回、真实事件数、匹配数、未匹配 FP、Fully genuine false alarm、
Frame F1、参数、显存和训练耗时，均保存在对应子目录的 JSON/CSV 文件中。

文件名和 SHA256 清单见 `SHA256SUMS.txt`。

> 2026-12-10 清理：11 月 23 日之前的旧 pilot/历史 A-B 记录已删除；本目录只保留统一原生 20 ms 协议结果。

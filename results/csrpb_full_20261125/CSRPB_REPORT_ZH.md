# PS20 B1：Cross-Scale Relative Position Bias 正式结果

## 协议与冻结

- 源码快照：`882a079f0faa70464a2b352491552db5099a9540`。
- 数据：TRAIN 6345、DEV 2484、EVAL 3562；只使用原生 20 ms 标签。
- 训练：seeds 666, 667, 668，每个 run 20 epoch。
- B1 是唯一的正式 Cross-Attention 路线，使用逐尺度、逐头的跨尺度相对时间位置偏置。
- DEV 仅在真实时长 FPR≤5% 的阈值中按 Event-F1@IoU0.5 选 epoch；冻结后才运行 EVAL。
- EVAL 使用各 run 自身冻结的 DEV 阈值，未重新校准。

## 实现核验

实现检查记录在 `checks.json`：相对时间索引覆盖预期范围，160 ms 同一粗 token 对首/末 20 ms Query 分别对应 +70/−70 ms，新增参数 280，不允许访问的 token 始终被 mask，CPU/CUDA 与真实 batch smoke test 通过。

## DEV 均值

| 指标 | B1 |
|---|---:|
| Event-F1@IoU0.5 | 84.9109 |
| Event Precision | 85.2298 |
| Event Recall | 84.6024 |
| 0–40 ms Recall | 76.4490 |
| 40–80 ms Recall | 72.9167 |
| 80–160 ms Recall | 79.9069 |
| Real-duration FPR | 4.9999 |

## 冻结 EVAL 均值

| 指标 | B1 |
|---|---:|
| Event-F1@IoU0.5 | 74.1654 |
| Event Precision | 72.7125 |
| Event Recall | 75.7008 |
| 0–40 ms Recall | 69.9011 |
| 40–80 ms Recall | 69.6451 |
| 80–160 ms Recall | 73.8989 |
| Real-duration FPR | 6.5499 |

样本标准差、逐 seed 值、真实事件数、FP、完全真实录音误报、Frame-F1、参数、显存和耗时见 `results_by_seed.csv` 与 `summary.json`。

## 结论边界

B1 已成为正式 Cross-Attention 方案。这些结果支持当前固定划分和三个训练 seed 下的经验判断，但不能单独证明跨数据集泛化或新颖性。CS-RPB 是已有相对位置偏置范式在跨尺度时间结构上的适配。

# PS 原生 20 ms 最终基线汇总

## 1. 实验范围

- 数据集：PartialSpoof。
- Train / Dev / Eval：6,345 / 2,484 / 3,562 条。
- 唯一细粒度监督：原生 20 ms 标签。
- 40/80/160 ms 是模型尺度；160 ms 辅助目标由同一份 20 ms 标签派生。
- Dev 阈值约束：真实时长 FPR ≤5%。
- Eval 阈值：使用各 run 在 Dev 上冻结的阈值，不重新校准。

## 2. 当前基线组成

### 特征与层融合

- M：LogMel。
- W0：WavLM 第 6/9/12 层，所有位置共享全局层权重。
- G2：WavLM 第 6/9/12 层，每个 20 ms 位置动态生成层权重。

### 时间多尺度

- A：逐 20 ms 位置的动态尺度加权。
- B1：20 ms Query 对 40/80/160 ms 做局部 Cross-Attention，并加入
  Cross-Scale Relative Position Bias。

### 后处理

- REBR：冻结检测器上的事件边界残差修正。

## 3. 五 seed 特征与融合结果

| 方法 | EVAL Event-F1 | 0–40 ms Recall | Real-duration FPR |
|---|---:|---:|---:|
| M | 53.3969 ± 1.4819 | 58.2094 ± 1.4534 | 5.0056 ± 0.4853 |
| W0 | 74.0965 ± 0.4850 | 70.7934 ± 1.2116 | 6.6980 ± 0.3503 |
| G2 | 73.4194 ± 1.3294 | 69.8284 ± 1.5371 | 6.3752 ± 0.3557 |
| A | 73.6636 ± 1.1718 | 69.7355 ± 0.5357 | 6.5614 ± 0.2487 |

以上使用 seeds 666–670。G2 的 DEV 均值高于 W0，但 Eval 没有超过 W0，因此不能
宣称 G2 已稳定胜出。

## 4. 当前 B1 结果

B1 是当前唯一正式 Cross-Attention 方案。

| 指标 | DEV | EVAL |
|---|---:|---:|
| Event-F1@IoU0.5 | 84.9109 ± 0.7732 | 74.1654 ± 1.2541 |
| Event Precision | 85.2298 ± 1.4710 | 72.7125 ± 2.1587 |
| Event Recall | 84.6024 ± 0.2692 | 75.7008 ± 0.8174 |
| 0–40 ms Recall | 76.4490 ± 0.8458 | 69.9011 ± 0.7377 |
| 40–80 ms Recall | 72.9167 ± 1.8586 | 69.6451 ± 2.9103 |
| 80–160 ms Recall | 79.9069 ± 1.8111 | 73.8989 ± 1.0188 |
| Real-duration FPR | 4.9999 ± 0.0001 | 6.5499 ± 0.2497 |
| Frame F1 | 95.4589 ± 0.0969 | 89.8755 ± 0.3646 |

B1 使用 seeds 666–668。

## 5. A 与 B1 的同 seed 比较

为避免五 seed A 与三 seed B1 的样本数不一致，下面只取 A 的 seeds 666–668。

| 指标 | A | B1 |
|---|---:|---:|
| EVAL Event-F1 | 73.4762 | 74.1654 |
| EVAL Precision | 71.6418 | 72.7125 |
| EVAL Recall | 75.4383 | 75.7008 |
| 0–40 ms Recall | 69.9369 | 69.9011 |
| 40–80 ms Recall | 69.9620 | 69.6451 |
| 80–160 ms Recall | 74.6601 | 73.8989 |
| Real-duration FPR | 6.5297 | 6.5499 |

B1 总体 Event-F1、Precision、Recall 和 Frame-F1 更高；三个短时长桶的平均召回没有
全部超过 A，FPR 略高。结论应限定为“当前三 seed 总体指标更好”，不能写成所有
指标全面胜出。

## 6. REBR 的边界

REBR 使用同一检测器已经见过的 Train 预测，属于 **non-OOF**。B1+REBR 已使用
三个 B1 checkpoint 重新训练，并完成 DEV 冻结和 EVAL。

| B1 EVAL | R0 | B1+REBR R2 |
|---|---:|---:|
| Event-F1@IoU0.5 | 74.1654 | 74.7575 |
| Event-F1@IoU0.75 | 54.2951 | 55.8731 |
| Event-F1@IoU0.9 | 49.5667 | 51.1249 |
| Real-duration FPR | 6.5499 | 6.1070 |
| 0–40 ms Recall | 69.9011 | 70.7589 |
| 40–80 ms Recall | 69.6451 | 67.9341 |
| 80–160 ms Recall | 73.8989 | 74.1164 |

三个 seed 的 Event-F1 增益分别为 `+0.7725 / +0.2380 / +0.7659`。40–80 ms
平均召回下降，因此不能声称所有时长桶一致改善。

## 7. PS → LPS 跨数据集结果

LPS reduced 5% 的 3,800 条录音与 PS 各划分 UID 均无交集。使用 PS-Dev 冻结
阈值，不做 LPS 校准：

| LPS EVAL | B1 | B1+REBR |
|---|---:|---:|
| Event-F1@IoU0.5 | 15.4095 | 15.6156 |
| Event Precision | 13.7658 | 14.2289 |
| Event Recall | 17.8052 | 17.6315 |
| Frame F1 | 60.7243 | 60.3441 |
| Real-duration FPR | 46.5703 | 45.7156 |

B1+REBR 在三个 seed 上分别提高 Event-F1 `+0.2749 / +0.2456 / +0.0976`
个百分点，但绝对性能仍很低，真实语音误报接近一半。当前结论是：PS 模型不能
直接泛化到 LPS，必须进行目标域适配或重新训练。

## 8. LPS 内部重训练的单 seed 外部实验

为区分“PS 模型直接迁移”与“同一结构在 LPS 本地重训”，额外按说话人和来源组
隔离重新划分了 LPS，并在 Train/Dev/Test 上从头训练 G2、A、B0、B1。Test 不参与
epoch、阈值或结构选择。

| LPS Test | Event-F1@0.5 | Precision | Recall | Real-duration FPR |
|---|---:|---:|---:|---:|
| G2-only | 70.5435 | 79.1463 | 63.6275 | 3.4528 |
| A | 66.5635 | 70.2614 | 63.2353 | 11.9316 |
| B0 | 68.2748 | 73.3935 | 63.8235 | 6.6197 |
| B1 | 68.0422 | 66.6353 | 69.5098 | 9.0946 |
| B1+REBR | 68.0422 | 66.6353 | 69.5098 | 9.0946 |

这是单 seed 结果。G2-only 在该划分上的总体 Event-F1 和误报控制更好；B1 提高了
召回但精确率和 FPR 变差。B1+REBR 在 DEV 上没有找到满足 5% FPR 且优于原 B1 的
修正 epoch，按规则回退到 epoch 0，因此 Test 与 B1 相同。LPS Test 没有 0–40 ms
事件，40–80 ms 只有 7 个事件，本实验不能用于判断短事件优势。

## 9. 声学扰动鲁棒性

从完整 PS EVAL 中按录音伪造类型和最短原生 20 ms 伪造事件时长分层固定抽取
300 条，使用 W0、B1、B1+REBR 的 seed 666 冻结 checkpoint 和阈值评价 Clean、
噪声与 MP3 条件。

| 条件 | W0 Event-F1 | B1 Event-F1 | B1+REBR Event-F1 |
|---|---:|---:|---:|
| Clean | 72.1327 | 73.7219 | 74.2035 |
| Noise 20 dB | 60.3129 | 61.7131 | 62.2798 |
| Noise 10 dB | 50.5112 | 46.5877 | 47.5000 |
| MP3 128 kbps | 72.6014 | 73.6950 | 74.1886 |
| MP3 64 kbps | 72.8261 | 72.8953 | 72.8210 |

Clean、20 dB 噪声和 MP3 128 kbps 下最终模型最高；10 dB 噪声下 W0 反转超过
B1/B1+REBR，说明强噪声下自主模块的稳定性不足。该 300 条子集只用于鲁棒性分析，
不能替代正式全量 EVAL。详细报告见 `reports/ROBUSTNESS_20261130/`。

## 10. 完整指标发布入口

最终报告需要的逐 seed、DEV/EVAL 汇总、冻结阈值、时长分桶、REBR 修正前后、
PS→LPS 和 LPS 内部重训练指标统一收录在：

- `reports/COMPLETE_METRICS_20261130/`
- `reports/COMPLETE_METRICS_20261130/FINAL_RESULTS.csv`

该目录不包含原始音频、WavLM 权重或特征缓存。

## 11. 规范结果入口

- 五 seed 基线：`reports/BASELINES_5SEED_20261125/`
- B1 最终结果：`results/csrpb_full_20261125/`
- B1+REBR：`results/rebr_b1_full_20261125/`
- LPS：`results/lps_generalization_20261125/`
- LPS 内部重训练：`reports/LPS_EXTERNAL_RETRAIN_20261126/`
- 声学扰动鲁棒性：`reports/ROBUSTNESS_20261130/`
- 完整指标发布包：`reports/COMPLETE_METRICS_20261130/`
- A/B 历史结果：`results/full_ab/`
- REBR：`results/rebr_full/`

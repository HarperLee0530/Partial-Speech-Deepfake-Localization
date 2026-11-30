# REBR 全量实验审计

总体判定：PASS

- 所有受检 run 的 R0 均逐帧复现原二值 mask。
- 检测器与各自阈值在 REBR 训练中冻结。
- REBR checkpoint 在打开 EVAL 前冻结，测试后未重新选模型或调阈值。
- 修正前后候选数量一致，没有删除或新增 proposal。
- 训练来源明确为同一检测器的 train 内预测，属于 non-OOF。

完整哈希和逐项检查见 `REBR_AUDIT.json`。

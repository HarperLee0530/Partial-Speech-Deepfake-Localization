# Pilot A/B 独立审计

总体判定：PASS

- Train/Dev 数量：800/200
- Train/Dev 交集：0
- A/B 使用相同 Train UID：True
- A/B 使用相同 Dev UID：True
- EVAL 标签、音频和特征缓存均未使用。
- 全部运行只使用 DEV 做模型选择和阈值校准。
- 完整文件哈希见 `PILOT_AUDIT.json`。

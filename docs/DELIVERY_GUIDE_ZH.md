# 交付与复现说明

## 1. 交付包内容

`scripts/package_delivery.sh` 生成的压缩包包含：

- `ps20/`：数据构建、缓存、M/W0/G2、A、B1、REBR 和评价代码；
- `salf/model.py`：G2 与 CNN-BiGRU 的连接；
- `experiments/wavlm_ablation_ab_20261119/code/`：当前主干实际依赖；
- `configs/`：基线与正式实验配置；
- `scripts/`：数据、缓存、训练、冻结、评价和打包入口；
- `docs/`：协议、最终汇总、方法和演示文档；
- `reports/BASELINES_5SEED_20261125/`：五 seed 基线汇总；
- `results/csrpb_full_20261125/`：B1 三 seed 结果、报告、图和三个最佳权重；
- `provenance/`：源码对照与实验来源；
- `SHA256SUMS` 和 `DELIVERY_MANIFEST.json`。

交付包不包含：

- 原始音频；
- `microsoft/wavlm-base-plus` 大权重；
- WavLM 三层特征缓存；
- 逐 epoch optimizer/RNG 状态；
- 逐录音超大数组。

## 2. 数据目录要求

交付后应准备：

```text
data/
  ps20_full/
    audit.json
    sample_audit.json
    manifests/
    labels20/
    labels160_derived/
  ps20_eval/
    audit.json
    sample_audit.json
    manifests/
    labels20/
    labels160_derived/
```

WavLM 模型目录应包含：

```text
pytorch_model.bin
config.json
preprocessor_config.json
```

本实验固定 revision：

```text
4c66d4806a428f2e922ccfa1a962776e232d487b
```

权重 SHA256：

```text
3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51
```

## 3. 安装

建议使用 CUDA 环境：

```bash
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD:$PWD/experiments/wavlm_ablation_ab_20261119/code"
```

本项目 GPU 结果在 Python 3.12.3、PyTorch 2.8.0+cu128、CUDA 12.8 和
RTX 4090 上完成。不同版本可以运行，但重新报告结果时应记录实际环境。

## 4. 结构自检

```bash
python -m ps20.baseline_smoke \
  --config configs/baselines_20only.json \
  --cache /path/to/cache \
  --output /path/to/new_smoke_output

python -m ps20.rebr_selftest
python -m ps20.csrpb_checks \
  --config configs/csrpb_full.json \
  --reference-model provenance/reference_882a079/ps20/pilot_model.py \
  --checkpoint /path/to/legacy_b/best.pt \
  --output /path/to/new_checks_output \
  --cache /path/to/cache \
  --device cuda
```

如果交付环境没有旧 B checkpoint，`csrpb_checks` 的历史兼容性检查不能运行；
其余 B1 数学、索引、mask 和梯度检查仍应在有对应输入时完成。

## 5. 数据与特征缓存

先核对数据和标签：

```bash
python -m ps20.data_build \
  --source /path/to/official_ps \
  --fixed-ids /path/to/ps_fixed_ids.json \
  --output data/ps20_full
```

再建立 WavLM 特征缓存：

```bash
bash scripts/build_data_and_cache.sh
```

缓存必须核对以下来源：

- 音频 UID；
- 采样率和时长；
- 原生 20 ms 标签哈希；
- 派生 160 ms 辅助标签哈希；
- WavLM revision 和权重哈希；
- 20 ms 输出时间格。

## 6. 当前正式实验入口

### M / W0 / G2

五 seed 配置：

```bash
CONFIG="$PWD/configs/baselines_20only.json" \
CACHE="/path/to/cache" \
RUNS="$PWD/runs/baselines_20only" \
bash scripts/baselines_train_eval.sh
```

### A

```bash
CONFIG="$PWD/configs/formal_5seed_ab.json" \
bash scripts/full_ab_train_all.sh
```

### B1

```bash
bash scripts/run_csrpb_full.sh preflight
bash scripts/run_csrpb_full.sh train
bash scripts/run_csrpb_full.sh dev
bash scripts/run_csrpb_full.sh eval
bash scripts/run_csrpb_full.sh report
```

### REBR

```bash
bash scripts/rebr_full_ab.sh
```

REBR 必须明确记录训练预测来源。当前历史结果使用的是 non-OOF Train 预测。

## 7. 复现注意事项

- Eval 只能在配置、epoch 和阈值冻结后打开。
- 5% FPR 是 Dev 预算，不代表 Eval 自动满足 5%。
- B1 的正式结果是 seeds 666–668；不能把五 seed A 与三 seed B1 直接当成同样本数
  比较，公平比较应取 A 的相同 seeds。
- 旧 160 ms 标签不能作为细粒度监督。
- 历史 B+REBR 不能改名为 B1+REBR；如需该组合，应重新训练 REBR。
- 报告中的 `best.pt` 是 Dev 选择后的最终 checkpoint，不是最后一个 epoch。

## 8. 打包

工作区提交干净后运行：

```bash
bash scripts/package_delivery.sh
```

输出：

```text
dist/PS20_Native20_CSRPB_20261125.zip
dist/PS20_Native20_CSRPB_20261125.zip.sha256
```

脚本会拒绝打包有未提交修改的工作区，并拒绝覆盖已有压缩包。

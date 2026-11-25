# PS Partial Speech Deepfake Localization 代码说明

本压缩包包含可运行代码、配置、脚本、一个说明文档和正式实验权重。原始音频、
WavLM 预训练大权重、特征缓存、逐 epoch 状态、预测数组、图表和演示材料未打包。

## 1. 当前实验口径

- 数据集：PartialSpoof。
- TRAIN / DEV / EVAL：6,345 / 2,484 / 3,562 条。
- 唯一细粒度真值：官方原生 20 ms 标签。
- 内部标签方向：`1=fake, 0=real`。
- WavLM-Base-Plus 第 6/9/12 层冻结。
- 40/80/160 ms 为模型尺度，160 ms 辅助目标由 20 ms 标签每八帧
  `any(fake)` 派生。
- DEV 使用真实时长 FPR≤5% 的阈值；配置冻结后才评价 EVAL。

## 2. 当前代码包含的方法

### 特征与层融合基线

- M：LogMel 普通特征。
- W0：WavLM 三层全局共享权重。
- G2：WavLM 三层逐 20 ms 位置动态融合。

### 时间多尺度

- A：逐 20 ms 位置学习 40/80/160 ms 三个尺度权重。
- B1：20 ms Query 与 40/80/160 ms 做局部 Cross-Attention，并使用跨尺度
  相对时间位置偏置 CS-RPB。B1 是当前唯一正式 Cross-Attention 路线。

### 边界修正

- REBR：冻结检测器上的事件边界残差回归。
- REBR 训练若使用检测器已见过的 Train 预测，必须标注为 `non-OOF`。

## 3. 目录结构

```text
README.md
requirements.txt
configs/
ps20/
salf/
scripts/
experiments/wavlm_ablation_ab_20261119/code/
weights/
```

`experiments/wavlm_ablation_ab_20261119/code/cnn_ps/` 是当前代码实际导入的
CNN-BiGRU、WavLM 缓存和评价依赖。路径中的日期是历史来源，不表示该目录可以删除。

`weights/` 中的每个 `.pt` 都包含对应方法的模型状态、训练协议、选中 epoch 和
DEV 冻结阈值。权重按方法、seed 命名；不包含逐 epoch 副本。

## 4. 环境

```bash
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD:$PWD/experiments/wavlm_ablation_ab_20261119/code"
```

正式结果使用 Python 3.12.3、PyTorch 2.8.0+cu128、CUDA 12.8 和 RTX 4090
完成。使用其他版本时应重新记录环境。

## 5. 外部数据要求

代码包不包含以下文件：

```text
data/ps20_full/
data/ps20_eval/
WavLM-Base-Plus/pytorch_model.bin
WavLM 三层特征缓存
```

实际运行前需按原数据协议准备固定 UID、原生 20 ms 标签、音频和 WavLM 特征。
WavLM 固定 revision：

```text
4c66d4806a428f2e922ccfa1a962776e232d487b
```

WavLM 权重 SHA256：

```text
3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51
```

## 6. 主要运行入口

### 结构自检

```bash
python -m ps20.rebr_selftest

python -m ps20.csrpb_checks \
  --config configs/csrpb_full.json \
  --reference-model provenance/reference_882a079/ps20/pilot_model.py \
  --checkpoint /path/to/legacy_checkpoint.pt \
  --output /path/to/new_check_output \
  --cache /path/to/cache \
  --device cuda
```

源码包没有包含 `provenance/reference_882a079/`，因此只有具备该参考快照时才可运行
最后一项完整兼容性检查。B1 的当前训练入口是：

```bash
bash scripts/run_csrpb_full.sh preflight
bash scripts/run_csrpb_full.sh train
bash scripts/run_csrpb_full.sh dev
bash scripts/run_csrpb_full.sh eval
bash scripts/run_csrpb_full.sh report
```

### M / W0 / G2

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

### REBR

```bash
bash scripts/rebr_b1_full.sh
```

### PS → LPS 冻结泛化

LPS 数据不包含在代码包中。准备 LPS manifest、audio 和原生 20 ms labels 后：

```bash
LPS_RAW=/path/to/lps_reduced \
bash scripts/lps_generalization.sh
```

脚本只使用 PS Dev 冻结的 B1 checkpoint、阈值和 B1+REBR checkpoint，LPS 不参与
训练、选模或阈值调整。

## 7. 已包含的权重

当前可核验并实际打包的权重为：

- `weights/M/`：M 的 seeds 666–670；
- `weights/W0/`：W0 的 seeds 666–670；
- `weights/G2/`：G2 的 seeds 666–670；
- `weights/A/`：A 的 seeds 666–670；
- `weights/B1/B1_666_best.pt`、`B1_667_best.pt`、`B1_668_best.pt`；
- `weights/REBR/A_666_rebr_best.pt` 至 `A_670_rebr_best.pt`，训练预测为 non-OOF。
- `weights/REBR_B1/B1_666_rebr_best.pt` 至 `B1_668_rebr_best.pt`，这是以
  对应 B1 checkpoint 为冻结检测器重新训练的 REBR。

每个 `.pt` 内部都含对应 run 的 `seed`、选中 `epoch`、DEV `threshold` 和完整模型
状态。B1+REBR 没有复用历史 B 的 REBR 权重。

权重是模型文件，不应使用普通 Git 文本接口修改；请以压缩包内 SHA256 和
checkpoint 自带的协议字段核验来源。

## 8. 已得到的最终 B1 指标

以下信息只用于说明代码对应结果。B1 使用三个训练 seed，冻结 EVAL
Event-F1@IoU0.5 均值为 `74.1654%`，样本标准差为 `1.2541%`，
Real-duration FPR 为 `6.5499%`。B1+REBR 的 Event-F1 均值为 `74.7575%`，
逐 seed 增益为 `+0.7725 / +0.2380 / +0.7659` 个百分点；训练来源仍为 non-OOF。

PS→LPS 冻结跨数据集评测中，B1 的 Event-F1 为 `15.4095%`，
Real-duration FPR 为 `46.5703%`；B1+REBR 为 `15.6156%` / `45.7156%`。
结果表明存在明显域偏移，不能声称 PS 模型可直接泛化到 LPS。

## 9. 重要边界

- 不使用旧 160 ms 标签作为细粒度监督。
- 不能使用 EVAL 选择 epoch、seed 或阈值。
- B1 已取代无位置偏置的 Cross-Attention 版本。
- B1+REBR 必须与对应的 B1 checkpoint 和固定 DEV 阈值配套使用。

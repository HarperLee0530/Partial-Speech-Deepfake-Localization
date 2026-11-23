#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
DATA="${DATA:-$ROOT/data/ps20_full}"
CACHE="${CACHE:-/root/ps20_cache/full_ab}"
LABELS="${LABELS:-$ROOT/pilot_labels/data/reduced}"
AUDIO="${AUDIO:-/root/autodl-tmp/Partial-Speech-Deepfake-Localization/input}"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"

cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/experiments/wavlm_ablation_ab_20261119/code"

if [ ! -f "$DATA/sample_audit.json" ]; then
  "$PYTHON" -B -m ps20.pilot_sample \
    --labels-root "$LABELS" \
    --audio-root "$AUDIO" \
    --fixed-ids "$ROOT/experiments/wavlm_ablation_ab_20261119/code/manifests/ps_fixed_ids.json" \
    --output "$DATA" \
    --train 6345 --dev 2484 --seed 20261123
fi

mkdir -p "$CACHE/reference" "$CACHE/layers"
if [ ! -e "$CACHE/layers/train" ]; then
  mkdir -p /dev/shm/ps20_full_ab_layers_train
  ln -s /dev/shm/ps20_full_ab_layers_train "$CACHE/layers/train"
fi

"$PYTHON" -B -m ps20.cache \
  --data "$DATA" \
  --cache "$CACHE" \
  --model-config "$ROOT/experiments/wavlm_ablation_ab_20261119/code/configs/cnn_ps_structure.json" \
  --wavlm-model "/root/autodl-tmp/Partial-Speech-Deepfake-Localization/work/models/wavlm-base-plus" \
  --splits train dev \
  --device "${DEVICE:-cuda}" \
  --reference-threads "${REFERENCE_THREADS:-4}" \
  --wavlm-workers "${WAVLM_WORKERS:-3}"


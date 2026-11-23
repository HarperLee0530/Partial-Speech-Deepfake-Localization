#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
DATA="${DATA:-$ROOT/data/ps20_v1}"
CACHE="${CACHE:-$ROOT/cache}"
INPUT="${INPUT:-$ROOT/extracted/data/reduced}"
CONFIG="${CONFIG:-$ROOT/configs/experiments.json}"
WAVLM="${WAVLM:-$ROOT/models/wavlm-base-plus}"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"

cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/experiments/wavlm_ablation_ab_20261119/code"

if [ ! -f "$DATA/audit.json" ]; then
  "$PYTHON" -B -m ps20.data_build \
    --source "$INPUT" \
    --fixed-ids "$ROOT/experiments/wavlm_ablation_ab_20261119/code/manifests/ps_fixed_ids.json" \
    --output "$DATA"
fi

"$PYTHON" -B -m ps20.cache \
  --data "$DATA" \
  --cache "$CACHE" \
  --model-config "$ROOT/experiments/wavlm_ablation_ab_20261119/code/configs/cnn_ps_structure.json" \
  --wavlm-model "$WAVLM" \
  --splits train dev \
  --device "${DEVICE:-cuda}" \
  --reference-threads "${REFERENCE_THREADS:-4}" \
  --wavlm-workers "${WAVLM_WORKERS:-2}"


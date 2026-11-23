#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
CONFIG="${CONFIG:-$ROOT/configs/experiments.json}"
DATA="${DATA:-$ROOT/data/ps20_v1}"
CACHE="${CACHE:-$ROOT/cache}"
RUNS="${RUNS:-$ROOT/runs}"
WAVLM="${WAVLM:-$ROOT/models/wavlm-base-plus}"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"

cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/experiments/wavlm_ablation_ab_20261119/code"

"$PYTHON" -B -m ps20.freeze --output "$RUNS" --config "$CONFIG"

if [ ! -f "$CACHE/layers/eval/complete.json" ]; then
  "$PYTHON" -B -m ps20.cache \
    --data "$DATA" \
    --cache "$CACHE" \
    --model-config "$ROOT/experiments/wavlm_ablation_ab_20261119/code/configs/cnn_ps_structure.json" \
    --wavlm-model "$WAVLM" \
    --splits eval \
    --frozen-plan "$RUNS/frozen.json" \
    --device "${DEVICE:-cuda}" \
    --reference-threads "${REFERENCE_THREADS:-4}" \
    --wavlm-workers "${WAVLM_WORKERS:-2}"
fi

"$PYTHON" -B -m ps20.evaluate \
  --config "$CONFIG" \
  --cache "$CACHE" \
  --frozen "$RUNS/frozen.json" \
  --output "$RUNS" \
  --device "${DEVICE:-cuda}" \
  --threads "${THREADS:-4}"

"$PYTHON" -B -m ps20.report \
  --config "$CONFIG" \
  --data "$DATA" \
  --output "$RUNS"

"$PYTHON" -B -m ps20.audit_results \
  --config "$CONFIG" \
  --data "$DATA" \
  --cache "$CACHE" \
  --output "$RUNS"


#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
DATA="${DATA:-$ROOT/data/ps20_eval}"
CACHE="${CACHE:-/root/ps20_cache/full_ab_v2}"
RUNS="${RUNS:-$ROOT/results/full_ab}"
CONFIG="${CONFIG:-$ROOT/configs/full_ab.json}"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"

cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/experiments/wavlm_ablation_ab_20261119/code"

if [ ! -f "$RUNS/frozen_dev.json" ]; then
  echo "Missing frozen DEV plan; refusing to open EVAL." >&2
  exit 1
fi

if [ ! -f "$DATA/sample_audit.json" ]; then
  "$PYTHON" -B -m ps20.eval_data_build \
    --labels-root "$ROOT/eval_labels/data/reduced" \
    --audio-root /root/autodl-tmp/Partial-Speech-Deepfake-Localization/input \
    --fixed-ids "$ROOT/experiments/wavlm_ablation_ab_20261119/code/manifests/ps_fixed_ids.json" \
    --output "$DATA" \
    --frozen-dev "$RUNS/frozen_dev.json"
fi

"$PYTHON" -B -m ps20.cache \
  --data "$DATA" \
  --cache "$CACHE" \
  --model-config "$ROOT/experiments/wavlm_ablation_ab_20261119/code/configs/cnn_ps_structure.json" \
  --wavlm-model "/root/autodl-tmp/Partial-Speech-Deepfake-Localization/work/models/wavlm-base-plus" \
  --splits eval \
  --frozen-plan "$RUNS/frozen_dev.json" \
  --device "${DEVICE:-cuda}" \
  --reference-threads "${REFERENCE_THREADS:-4}" \
  --wavlm-workers "${WAVLM_WORKERS:-3}"

"$PYTHON" -B -m ps20.test_evaluate \
  --config "$CONFIG" \
  --data "$DATA" \
  --cache "$CACHE" \
  --output "$RUNS" \
  --device "${DEVICE:-cuda}" \
  --threads "${THREADS:-4}"

"$PYTHON" -B -m ps20.test_report \
  --config "$CONFIG" \
  --data "$DATA" \
  --output "$RUNS"

"$PYTHON" -B -m ps20.test_audit \
  --config "$CONFIG" \
  --data "$DATA" \
  --cache "$CACHE" \
  --output "$RUNS"


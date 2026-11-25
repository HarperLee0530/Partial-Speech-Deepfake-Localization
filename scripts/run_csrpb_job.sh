#!/usr/bin/env bash
set -euo pipefail

METHOD="$1"
SEED="$2"
ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
CONFIG="${CONFIG:-$ROOT/configs/csrpb_full.json}"
CACHE="${CACHE:-/root/ps20_cache/full_ab_v2}"
RUNS="${RUNS:-$ROOT/results/csrpb_full_20261125}"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"

cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/experiments/wavlm_ablation_ab_20261119/code"
mkdir -p "$RUNS/logs"

"$PYTHON" -B -X utf8 -u -m ps20.pilot_train \
  --method "$METHOD" \
  --seed "$SEED" \
  --config "$CONFIG" \
  --cache "$CACHE" \
  --output "$RUNS" \
  --epochs 20 \
  --batch-size 8 \
  --device "${DEVICE:-cuda}" \
  --threads "${THREADS:-4}" \
  2>&1 | tee "$RUNS/logs/${METHOD}_${SEED}.log"

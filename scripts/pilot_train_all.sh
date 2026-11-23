#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
CONFIG="${CONFIG:-$ROOT/configs/pilot_ab.json}"
CACHE="${CACHE:-$ROOT/cache/pilot}"
RUNS="${RUNS:-$ROOT/runs/pilot_ab}"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"

cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/experiments/wavlm_ablation_ab_20261119/code"
mkdir -p "$RUNS/logs"

for seed in 666 667; do
  for method in A B; do
    "$PYTHON" -B -X utf8 -u -m ps20.pilot_train \
      --method "$method" \
      --seed "$seed" \
      --config "$CONFIG" \
      --cache "$CACHE" \
      --output "$RUNS" \
      --device "${DEVICE:-cuda}" \
      --threads "${THREADS:-4}" \
      2>&1 | tee "$RUNS/logs/${method}_${seed}.log"
  done
done

"$PYTHON" -B -m ps20.pilot_evaluate \
  --config "$CONFIG" \
  --data "$ROOT/data/pilot_v1" \
  --cache "$CACHE" \
  --output "$RUNS" \
  --device "${DEVICE:-cuda}" \
  --threads "${THREADS:-4}"

"$PYTHON" -B -m ps20.pilot_report \
  --config "$CONFIG" \
  --data "$ROOT/data/pilot_v1" \
  --output "$RUNS"

"$PYTHON" -B -m ps20.pilot_audit \
  --config "$CONFIG" \
  --data "$ROOT/data/pilot_v1" \
  --cache "$CACHE" \
  --output "$RUNS"


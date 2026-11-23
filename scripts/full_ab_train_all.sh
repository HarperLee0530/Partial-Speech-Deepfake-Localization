#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
CONFIG="${CONFIG:-$ROOT/configs/full_ab.json}"
CACHE="${CACHE:-/root/ps20_cache/full_ab}"
RUNS="${RUNS:-$ROOT/results/full_ab}"
JOBS="${JOBS:-2}"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"

cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/experiments/wavlm_ablation_ab_20261119/code"
mkdir -p "$RUNS/logs"

printf '%s\n' \
  A 666 A 667 A 668 B 666 B 667 B 668 |
  xargs -n 2 -P "$JOBS" bash "$ROOT/scripts/run_full_ab_job.sh"

"$PYTHON" -B -m ps20.pilot_evaluate \
  --config "$CONFIG" \
  --data "$ROOT/data/ps20_full" \
  --cache "$CACHE" \
  --output "$RUNS" \
  --device "${DEVICE:-cuda}" \
  --threads "${THREADS:-4}"

"$PYTHON" -B -m ps20.pilot_report \
  --config "$CONFIG" \
  --data "$ROOT/data/ps20_full" \
  --output "$RUNS"

"$PYTHON" -B -m ps20.pilot_audit \
  --config "$CONFIG" \
  --data "$ROOT/data/ps20_full" \
  --cache "$CACHE" \
  --output "$RUNS"


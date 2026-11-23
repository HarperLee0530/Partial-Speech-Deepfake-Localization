#!/usr/bin/env bash
set -euo pipefail

ARM="$1"
SEED="$2"
ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
CONFIG="${CONFIG:-$ROOT/configs/experiments.json}"
CACHE="${CACHE:-$ROOT/cache}"
RUNS="${RUNS:-$ROOT/runs}"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"

cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/experiments/wavlm_ablation_ab_20261119/code"
mkdir -p "$RUNS/logs"

"$PYTHON" -B -X utf8 -u -m ps20.train \
  --arm "$ARM" \
  --seed "$SEED" \
  --config "$CONFIG" \
  --cache "$CACHE" \
  --output "$RUNS" \
  --device "${DEVICE:-cuda}" \
  --threads "${THREADS:-2}" \
  2>&1 | tee "$RUNS/logs/${ARM}_${SEED}.log"


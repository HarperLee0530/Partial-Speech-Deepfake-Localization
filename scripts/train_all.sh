#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
CONFIG="${CONFIG:-$ROOT/configs/experiments.json}"
CACHE="${CACHE:-$ROOT/cache}"
RUNS="${RUNS:-$ROOT/runs}"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"

cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/experiments/wavlm_ablation_ab_20261119/code"
mkdir -p "$RUNS"

for seed in 666 667 668; do
  for arm in E0 A0 S1 E2 E3; do
    "$PYTHON" -B -X utf8 -u -m ps20.train \
      --arm "$arm" \
      --seed "$seed" \
      --config "$CONFIG" \
      --cache "$CACHE" \
      --output "$RUNS" \
      --device "${DEVICE:-cuda}" \
      --threads "${THREADS:-4}"
  done
done


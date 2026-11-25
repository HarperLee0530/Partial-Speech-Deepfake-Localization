#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
RUNS="${RUNS:-$ROOT/results/rebr_full}"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"

cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/experiments/wavlm_ablation_ab_20261119/code"
mkdir -p "$RUNS"

"$PYTHON" -B -m ps20.rebr_selftest

for detector in A B; do
  tau=$("$PYTHON" -c "import json; print(json.load(open('results/full_ab/frozen_dev.json'))['records']['${detector}_666']['threshold'])")
  "$PYTHON" -B -X utf8 -u -m ps20.rebr \
    --detector "$detector" \
    --seed 666 \
    --checkpoint "results/full_ab/${detector}_666/best.pt" \
    --threshold "$tau" \
    --cache /root/ps20_cache/full_ab_v2 \
    --pilot-data data/ps20_full \
    --eval-data data/ps20_eval \
    --output "$RUNS/$detector" \
    --device cuda \
    --epochs 20 \
    --batch-size 64 \
    --patience 5
done

"$PYTHON" -B -m ps20.rebr_report --output "$RUNS" --stage full

"$PYTHON" -B -m ps20.rebr_audit \
  --output "$RUNS" \
  --train-data data/ps20_full \
  --eval-data data/ps20_eval

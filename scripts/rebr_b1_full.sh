#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
RUNS="${RUNS:-$ROOT/results/rebr_b1_full_20261125}"
CACHE="${CACHE:-/root/ps20_cache/csrpb_20261125}"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"
SEEDS="${SEEDS:-666 667 668}"
JOBS="${JOBS:-3}"

cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/experiments/wavlm_ablation_ab_20261119/code"
mkdir -p "$RUNS/logs"

"$PYTHON" -B -m ps20.rebr_selftest

pids=()
for seed in $SEEDS; do
  run="$RUNS/B1_${seed}"
  if [[ -f "$run/summary.json" ]]; then
    continue
  fi
  (
    tau="$("$PYTHON" -c "import json; print(json.load(open('results/csrpb_full_20261125/frozen_dev.json'))['records']['B1_${seed}']['threshold'])")"
    "$PYTHON" -B -X utf8 -u -m ps20.rebr \
      --detector B1 \
      --seed "$seed" \
      --checkpoint "results/csrpb_full_20261125/B1_${seed}/best.pt" \
      --threshold "$tau" \
      --cache "$CACHE" \
      --pilot-data data/ps20_full \
      --eval-data data/ps20_eval \
      --output "$run" \
      --device cuda \
      --epochs 20 \
      --batch-size 64 \
      --patience 5
  ) >"$RUNS/logs/B1_${seed}.log" 2>&1 &
  pids+=("$!")
  while [[ "$(jobs -rp | wc -l)" -ge "$JOBS" ]]; do
    wait -n
  done
done
for pid in "${pids[@]}"; do
  wait "$pid"
done

detectors=()
for seed in $SEEDS; do
  test -f "$RUNS/B1_${seed}/summary.json"
  detectors+=("B1_${seed}")
done

"$PYTHON" -B -m ps20.rebr_report \
  --output "$RUNS" \
  --stage full \
  --detectors "${detectors[@]}"

"$PYTHON" -B -m ps20.rebr_audit \
  --output "$RUNS" \
  --train-data data/ps20_full \
  --eval-data data/ps20_eval \
  --detectors "${detectors[@]}"

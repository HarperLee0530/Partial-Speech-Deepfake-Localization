#!/usr/bin/env bash
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
CONFIG="${CONFIG:-$ROOT/configs/baselines_20only.json}"
CACHE="${CACHE:-/root/ps20_cache/full_ab_v2}"
RUNS="${RUNS:-$ROOT/results/baselines_20only}"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"
export ROOT CONFIG CACHE RUNS PYTHON
cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/experiments/wavlm_ablation_ab_20261119/code"
mkdir -p "$RUNS/logs"
printf '%s\n' M 666 M 667 M 668 W0 666 W0 667 W0 668 | xargs -n 2 -P "${JOBS:-2}" bash "$ROOT/scripts/run_baseline_job.sh"
"$PYTHON" -B -m ps20.baseline_evaluate --config "$CONFIG" --data-dev "$ROOT/data/ps20_full" --data-eval "$ROOT/data/ps20_eval" --cache "$CACHE" --output "$RUNS" --device "${DEVICE:-cuda}" --threads "${THREADS:-4}"
"$PYTHON" -B -m ps20.baseline_report --config "$CONFIG" --data "$ROOT/data/ps20_full" --output "$RUNS"


#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:-all}"
ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
CONFIG="${CONFIG:-$ROOT/configs/csrpb_full.json}"
CACHE="${CACHE:-/root/ps20_cache/full_ab_v2}"
RUNS="${RUNS:-$ROOT/results/csrpb_full_20261125}"
DATA="${DATA:-$ROOT/data/ps20_full}"
EVAL_DATA="${EVAL_DATA:-$ROOT/data/ps20_eval}"
WAVLM="${WAVLM:-/root/autodl-tmp/Partial-Speech-Deepfake-Localization/work/models/wavlm-base-plus}"
MODEL_CONFIG="${MODEL_CONFIG:-$ROOT/experiments/wavlm_ablation_ab_20261119/code/configs/cnn_ps_structure.json}"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"
TRAIN_CACHE="${TRAIN_CACHE:-/dev/shm/ps20_full_ab_layers_train}"

cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/experiments/wavlm_ablation_ab_20261119/code"
mkdir -p "$RUNS/logs" "$TRAIN_CACHE"

build_cache() {
  mkdir -p "$CACHE/layers"
  if [[ ! -L "$CACHE/layers/train" ]]; then
    ln -s "$TRAIN_CACHE" "$CACHE/layers/train"
  fi
  if [[ ! -f "$CACHE/layers/train/complete.json" ]]; then
    "$PYTHON" -B -X utf8 -u -m ps20.cache \
      --data "$DATA" \
      --cache "$CACHE" \
      --model-config "$MODEL_CONFIG" \
      --wavlm-model "$WAVLM" \
      --splits train \
      --device "${DEVICE:-cuda}" \
      --reference-threads 4 \
      --wavlm-workers 2
  fi
}

preflight() {
  build_cache
  "$PYTHON" -B -X utf8 -u -m ps20.csrpb_data_audit \
    --data "$DATA" \
    --eval-data "$EVAL_DATA" \
    --cache "$CACHE" \
    --wavlm-model "$WAVLM" \
    --output "$RUNS"
  "$PYTHON" -B -X utf8 -u -m ps20.csrpb_checks \
    --config "$CONFIG" \
    --reference-model "$ROOT/provenance/reference_882a079/ps20/pilot_model.py" \
    --checkpoint "$ROOT/results/full_ab/B_666/best.pt" \
    --output "$RUNS" \
    --cache "$CACHE" \
    --device "${DEVICE:-cuda}" \
    --real-data-smoke
}

train_all() {
  if [[ ! -f "$RUNS/checks.json" ]]; then
    echo "Run preflight before training" >&2
    exit 2
  fi
  for seed in 666 667 668; do
    METHOD=B0 SEED="$seed" ROOT="$ROOT" CONFIG="$CONFIG" CACHE="$CACHE" RUNS="$RUNS" \
      "$ROOT/scripts/run_csrpb_job.sh" B0 "$seed" \
      >"$RUNS/logs/B0_${seed}.outer.log" 2>&1 &
    pid_b0=$!
    METHOD=B1 SEED="$seed" ROOT="$ROOT" CONFIG="$CONFIG" CACHE="$CACHE" RUNS="$RUNS" \
      "$ROOT/scripts/run_csrpb_job.sh" B1 "$seed" \
      >"$RUNS/logs/B1_${seed}.outer.log" 2>&1 &
    pid_b1=$!
    wait "$pid_b0"
    wait "$pid_b1"
  done
  for seed in 666 667 668; do
    test -f "$RUNS/B0_${seed}/complete.json"
    test -f "$RUNS/B1_${seed}/complete.json"
  done
}

freeze_dev() {
  "$PYTHON" -B -X utf8 -u -m ps20.pilot_evaluate \
    --config "$CONFIG" \
    --data "$DATA" \
    --cache "$CACHE" \
    --output "$RUNS" \
    --threads 4 \
    --device "${DEVICE:-cuda}"
}

evaluate_eval() {
  test -f "$RUNS/frozen_dev.json"
  "$PYTHON" -B -X utf8 -u -m ps20.test_evaluate \
    --config "$CONFIG" \
    --data "$EVAL_DATA" \
    --cache "$CACHE" \
    --output "$RUNS" \
    --threads 4 \
    --device "${DEVICE:-cuda}"
}

measure_and_report() {
  "$PYTHON" -B -X utf8 -u -m ps20.csrpb_latency \
    --config "$CONFIG" \
    --cache "$CACHE" \
    --output "$RUNS" \
    --batch-size 8 \
    --repeats 8 \
    --threads 4 \
    --device "${DEVICE:-cuda}"
  "$PYTHON" -B -X utf8 -u -m ps20.csrpb_report \
    --config "$CONFIG" \
    --output "$RUNS"
}

case "$ACTION" in
  preflight) preflight ;;
  train) train_all ;;
  dev) freeze_dev ;;
  eval) evaluate_eval ;;
  report) measure_and_report ;;
  all)
    preflight
    train_all
    freeze_dev
    evaluate_eval
    measure_and_report
    ;;
  *)
    echo "Usage: $0 {preflight|train|dev|eval|report|all}" >&2
    exit 2
    ;;
esac

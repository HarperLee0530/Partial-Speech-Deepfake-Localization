#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"
WAVLM="${WAVLM:-/root/autodl-tmp/Partial-Speech-Deepfake-Localization/work/models/wavlm-base-plus}"
MODEL_CONFIG="$ROOT/experiments/wavlm_ablation_ab_20261119/code/configs/cnn_ps_structure.json"
EVAL_REFERENCE="${EVAL_REFERENCE:-/root/ps20_cache/full_ab_v2/reference/eval}"
OUTPUT="${OUTPUT:-$ROOT/results/robustness_20261130}"
WORK="${WORK:-/dev/shm/ps20_robustness_20261130}"
FFMPEG="${FFMPEG:-ffmpeg}"

cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/experiments/wavlm_ablation_ab_20261119/code"
mkdir -p "$OUTPUT/logs" "$WORK/caches"

run_logged() {
  local name="$1"
  shift
  "$@" 2>&1 | tee -a "$OUTPUT/logs/${name}.log"
}

if [[ ! -f "$OUTPUT/sample/sample_audit.json" ]]; then
  run_logged prepare "$PYTHON" -B -X utf8 -u -m ps20.robustness_data \
    --eval-reference "$EVAL_REFERENCE" \
    --output "$OUTPUT" \
    --work "$WORK" \
    --sample-size 300 \
    --seed 20261130 \
    --ffmpeg "$FFMPEG" \
    --w0-checkpoint "$ROOT/results/formal_5seed/baselines/W0_666/best.pt" \
    --b1-checkpoint "$ROOT/results/csrpb_full_20261125/B1_666/best.pt"
fi

for condition in clean noise20 noise10 mp3_128 mp3_64; do
  if [[ ! -f "$WORK/caches/$condition/layers/eval/complete.json" ]]; then
    PS20_FROZEN_PLAN="$OUTPUT/sample/frozen_inputs.json" \
      run_logged "cache_$condition" "$PYTHON" -B -X utf8 -u -m ps20.cache \
      --data "$WORK/data/$condition" \
      --cache "$WORK/caches/$condition" \
      --model-config "$MODEL_CONFIG" \
      --wavlm-model "$WAVLM" \
      --splits eval \
      --frozen-plan "$OUTPUT/sample/frozen_inputs.json" \
      --device cuda \
      --reference-threads 4 \
      --wavlm-workers 2
  fi
done

run_logged evaluate "$PYTHON" -B -X utf8 -u -m ps20.robustness_evaluate \
  --work "$WORK" \
  --output "$OUTPUT" \
  --w0-checkpoint "$ROOT/results/formal_5seed/baselines/W0_666/best.pt" \
  --b1-checkpoint "$ROOT/results/csrpb_full_20261125/B1_666/best.pt" \
  --rebr-folder "$ROOT/results/rebr_b1_full_20261125/B1_666" \
  --b1-config "$ROOT/configs/csrpb_full.json" \
  --device cuda \
  --threads 4

run_logged report "$PYTHON" -B -X utf8 -u -m ps20.robustness_report \
  --output "$OUTPUT"

printf 'Robustness report: %s\n' "$OUTPUT/ROBUSTNESS_REPORT_ZH.md"

#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
LPS_RAW="${LPS_RAW:-/root/autodl-tmp/lps_reduced_20261111}"
LPS_DATA="${LPS_DATA:-$ROOT/data/lps20_eval}"
CACHE="${CACHE:-/root/ps20_cache/lps20_eval_20261125}"
RUNS="${RUNS:-$ROOT/results/lps_generalization_20261125}"
ALIGNED_AUDIO="${ALIGNED_AUDIO:-/dev/shm/lps20_eval_audio}"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"
WAVLM="${WAVLM:-/root/autodl-tmp/Partial-Speech-Deepfake-Localization/work/models/wavlm-base-plus}"
MODEL_CONFIG="$ROOT/experiments/wavlm_ablation_ab_20261119/code/configs/cnn_ps_structure.json"
FROZEN="$ROOT/results/csrpb_full_20261125/frozen_dev.json"

cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/experiments/wavlm_ablation_ab_20261119/code"
mkdir -p "$RUNS" "$(dirname "$CACHE")" /dev/shm/lps20_eval_layers "$ALIGNED_AUDIO"

if [[ ! -f "$LPS_DATA/sample_audit.json" ]]; then
  "$PYTHON" -B -X utf8 -u -m ps20.lps_build \
    --manifest "$LPS_RAW/manifests/lps.json" \
    --lps-root "$LPS_RAW/lps" \
    --output "$LPS_DATA" \
    --aligned-audio-root "$ALIGNED_AUDIO"
fi

mkdir -p "$CACHE/reference" "$CACHE/layers"
if [[ ! -e "$CACHE/layers/eval" ]]; then
  ln -s /dev/shm/lps20_eval_layers "$CACHE/layers/eval"
fi
if [[ ! -f "$CACHE/layers/eval/complete.json" ]]; then
  "$PYTHON" -B -X utf8 -u -m ps20.cache \
    --data "$LPS_DATA" \
    --cache "$CACHE" \
    --model-config "$MODEL_CONFIG" \
    --wavlm-model "$WAVLM" \
    --splits eval \
    --device cuda \
    --reference-threads 4 \
    --wavlm-workers 2 \
    --frozen-plan "$FROZEN"
fi

"$PYTHON" -B -X utf8 -u -m ps20.lps_evaluate \
  --config "$ROOT/configs/csrpb_full.json" \
  --cache "$CACHE" \
  --lps-data "$LPS_DATA" \
  --rebr-root "$ROOT/results/rebr_b1_full_20261125" \
  --output "$RUNS" \
  --device cuda \
  --threads 4

"$PYTHON" -B -X utf8 -u -m ps20.lps_report \
  --output "$RUNS" \
  --sample-audit "$LPS_DATA/sample_audit.json"

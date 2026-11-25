#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="PS20_Native20_Code_Weights_20261125"
OUTPUT="$ROOT/dist/$VERSION.zip"

if [[ -n "$(git -C "$ROOT" status --porcelain)" ]]; then
  echo "Refusing to package a dirty worktree. Commit changes first." >&2
  exit 2
fi
if [[ -e "$OUTPUT" ]]; then
  echo "Output already exists: $OUTPUT" >&2
  exit 2
fi

mkdir -p "$ROOT/dist"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
STAGE="$WORK/$VERSION"
mkdir -p "$STAGE"

cp "$ROOT/docs/CODE_PACKAGE_README.md" "$STAGE/README.md"
cp "$ROOT/requirements.txt" "$STAGE/requirements.txt"
rsync -a "$ROOT/configs" "$ROOT/ps20" "$ROOT/salf" "$ROOT/scripts" "$STAGE/"
mkdir -p "$STAGE/experiments/wavlm_ablation_ab_20261119"
rsync -a \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  "$ROOT/experiments/wavlm_ablation_ab_20261119/code" \
  "$STAGE/experiments/wavlm_ablation_ab_20261119/"

find "$STAGE" -type d -name __pycache__ -prune -exec rm -rf -- {} +
find "$STAGE" -type f \( -name '*.pyc' -o -name '*.log' -o -name '*.npz' \) -delete
find "$STAGE" -type f -name '*.md' ! -path "$STAGE/README.md" -delete

mkdir -p "$STAGE/weights"
for seed in 666 667 668 669 670; do
  source_file="$ROOT/results/formal_5seed/ab/A_${seed}/best.pt"
  if [[ ! -f "$source_file" ]]; then
    source_file="$ROOT/results/full_ab/A_${seed}/best.pt"
  fi
  if [[ -f "$source_file" ]]; then
    mkdir -p "$STAGE/weights/A"
    cp "$source_file" "$STAGE/weights/A/A_${seed}_best.pt"
  fi
  source_file="$ROOT/results/csrpb_full_20261125/B1_${seed}/best.pt"
  if [[ -f "$source_file" ]]; then
    mkdir -p "$STAGE/weights/B1"
    cp "$source_file" "$STAGE/weights/B1/B1_${seed}_best.pt"
  fi
  source_file="$ROOT/results/rebr_b1_full_20261125/B1_${seed}/rebr_best.pt"
  if [[ -f "$source_file" ]]; then
    mkdir -p "$STAGE/weights/REBR_B1"
    cp "$source_file" "$STAGE/weights/REBR_B1/B1_${seed}_rebr_best.pt"
  fi
  source_file="$ROOT/results/formal_5seed/rebr/A_${seed}/rebr_best.pt"
  if [[ ! -f "$source_file" ]]; then
    source_file="$ROOT/results/rebr_full/A_${seed}/rebr_best.pt"
  fi
  rebr_target="$STAGE/weights/REBR/A_${seed}_rebr_best.pt"
  if [[ ! -f "$source_file" && "$seed" == "666" ]]; then
    source_file="$ROOT/results/rebr_pilot/A/rebr_best.pt"
    rebr_target="$STAGE/weights/REBR/A_666_rebr_pilot_best.pt"
  fi
  if [[ -f "$source_file" ]]; then
    mkdir -p "$STAGE/weights/REBR"
    cp "$source_file" "$rebr_target"
  fi
done

for method in M W0 G2; do
  for seed in 666 667 668 669 670; do
    source_file="$ROOT/results/formal_5seed/baselines/${method}_${seed}/best.pt"
    if [[ ! -f "$source_file" ]]; then
      source_file="$ROOT/results/baselines_20only/${method}_${seed}/best.pt"
    fi
    if [[ -f "$source_file" ]]; then
      mkdir -p "$STAGE/weights/$method"
      cp "$source_file" "$STAGE/weights/$method/${method}_${seed}_best.pt"
    fi
  done
done

(
  cd "$WORK"
  /usr/bin/zip -q -r "$OUTPUT" "$VERSION"
)

(
  cd "$ROOT/dist"
  shasum -a 256 "$(basename "$OUTPUT")" > "$(basename "$OUTPUT").sha256"
)

echo "$OUTPUT"
echo "$OUTPUT.sha256"

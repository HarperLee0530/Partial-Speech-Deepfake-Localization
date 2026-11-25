#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="PS20_Native20_CSRPB_20261125"
OUTPUT_DIR="$ROOT/dist"
OUTPUT="$OUTPUT_DIR/$VERSION.zip"

if [[ -n "$(git -C "$ROOT" status --porcelain)" ]]; then
  echo "Refusing to package a dirty worktree. Commit changes first." >&2
  exit 2
fi
if [[ -e "$OUTPUT" ]]; then
  echo "Output already exists: $OUTPUT" >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
STAGE="$WORK/$VERSION"
mkdir -p "$STAGE"

# Source, configurations, and reproducibility material.
rsync -a \
  "$ROOT/README.md" \
  "$ROOT/PROJECT_MAP.md" \
  "$ROOT/CSRPB_README.md" \
  "$ROOT/requirements.txt" \
  "$ROOT/.gitignore" \
  "$ROOT/configs" \
  "$ROOT/docs" \
  "$ROOT/ps20" \
  "$ROOT/salf" \
  "$ROOT/scripts" \
  "$ROOT/provenance" \
  "$STAGE/"

mkdir -p "$STAGE/experiments/wavlm_ablation_ab_20261119"
rsync -a \
  "$ROOT/experiments/wavlm_ablation_ab_20261119/code" \
  "$STAGE/experiments/wavlm_ablation_ab_20261119/"

# Final reports, compact result records, and B1 checkpoints.
mkdir -p "$STAGE/reports" "$STAGE/results"
rsync -a \
  "$ROOT/reports/BASELINES_5SEED_20261125" \
  "$ROOT/reports/presentation" \
  "$STAGE/reports/"
rsync -a \
  --exclude='*/epochs' \
  --exclude='*.npz' \
  --exclude='*per_recording.json' \
  --exclude='real_smoke_state.pt' \
  --exclude='logs' \
  "$ROOT/results/csrpb_full_20261125" \
  "$STAGE/results/"

for report in \
  FULL_AB_REPORT.md \
  FULL_AB_TEST_REPORT.md \
  FULL_AB_AUDIT.md \
  FULL_AB_TEST_AUDIT.md \
  REBR_PILOT_REPORT.md; do
  if [[ -f "$ROOT/reports/$report" ]]; then
    cp "$ROOT/reports/$report" "$STAGE/reports/"
  fi
done

(
  cd "$STAGE"
  find . -type f ! -name SHA256SUMS -print | LC_ALL=C sort | while IFS= read -r file; do
    shasum -a 256 "$file"
  done > SHA256SUMS
)

cat > "$STAGE/DELIVERY_MANIFEST.json" <<EOF
{
  "name": "$VERSION",
  "source_commit": "$(git -C "$ROOT" rev-parse HEAD)",
  "source_branch": "$(git -C "$ROOT" branch --show-current)",
  "created": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "contains_data": false,
  "contains_wavlm_weights": false,
  "contains_feature_cache": false,
  "contains_b1_checkpoints": true,
  "contains_epoch_states": false
}
EOF

(
  cd "$WORK"
  /usr/bin/zip -q -r "$OUTPUT" "$VERSION"
)

(
  cd "$OUTPUT_DIR"
  shasum -a 256 "$(basename "$OUTPUT")" > "$(basename "$OUTPUT").sha256"
)

echo "$OUTPUT"
echo "$OUTPUT.sha256"

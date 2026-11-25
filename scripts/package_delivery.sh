#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="PS20_Native20_Code_20261125"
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
find "$STAGE" -type f \( -name '*.pyc' -o -name '*.log' -o -name '*.pt' -o -name '*.npz' \) -delete
find "$STAGE" -type f -name '*.md' ! -path "$STAGE/README.md" -delete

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

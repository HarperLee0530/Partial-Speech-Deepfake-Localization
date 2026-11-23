#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
CACHE="${CACHE:-$ROOT/cache}"
TRAIN_LAYERS_TMPFS="${TRAIN_LAYERS_TMPFS:-/dev/shm/ps20_layers_train}"

cd "$ROOT"
mkdir -p "$CACHE/reference" "$CACHE/layers" "$CACHE/../runs"

if [ -L "$CACHE/layers/train" ]; then
  printf 'Train layers already linked: %s\n' "$(readlink "$CACHE/layers/train")"
elif [ -e "$CACHE/layers/train" ]; then
  printf 'Train layers already exist at %s; leaving them unchanged.\n' "$CACHE/layers/train"
else
  mkdir -p "$TRAIN_LAYERS_TMPFS"
  ln -s "$TRAIN_LAYERS_TMPFS" "$CACHE/layers/train"
  printf 'Linked %s -> %s\n' "$CACHE/layers/train" "$TRAIN_LAYERS_TMPFS"
fi

du -sh "$CACHE"/* 2>/dev/null || true
df -h "$CACHE" "$TRAIN_LAYERS_TMPFS"


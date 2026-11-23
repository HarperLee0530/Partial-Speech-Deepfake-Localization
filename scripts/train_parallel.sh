#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
JOBS="${JOBS:-2}"
RUNS="${RUNS:-$ROOT/runs}"

mkdir -p "$RUNS/logs"
printf '%s\n' \
  E0 666 E0 667 E0 668 \
  A0 666 A0 667 A0 668 \
  S1 666 S1 667 S1 668 \
  E2 666 E2 667 E2 668 \
  E3 666 E3 667 E3 668 |
  xargs -n 2 -P "$JOBS" bash "$ROOT/scripts/run_job.sh"


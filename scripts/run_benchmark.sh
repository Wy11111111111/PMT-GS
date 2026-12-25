#!/usr/bin/env bash
# Pure-forward latency / FPS / peak-memory benchmark (ATW-GS M0 and final PMT-GS).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python "$ROOT/tools/benchmark_efficiency.py" \
  --data-root "${DATA_ROOT:-$ROOT/data/nerf_synthetic}" \
  --checkpoints "${MODEL_ROOT:-$ROOT/output/T1_x1}" \
  --output-dir "${OUTPUT_ROOT:-$ROOT/results/benchmark}" "$@"

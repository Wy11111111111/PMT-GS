#!/usr/bin/env bash
# Reproduce the 30k ATW-GS base checkpoints used by PMT-GS (Mip-NeRF 360, -r 4).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT/data/mipnerf360}"
OUT_ROOT="${OUT_ROOT:-$ROOT/output/T3a_x1}"
export PYTHONUNBUFFERED=1
SCENES="${SCENES:-bicycle bonsai counter flowers garden kitchen room stump treehill}"
for scene in $SCENES; do
  echo "=== training $scene -> $OUT_ROOT/$scene ==="
  python "$ROOT/train.py" \
    -m "$OUT_ROOT/$scene" -s "$DATA_ROOT/$scene" \
    --eval --filter3d --hybrid_window -r 4 \
    --train_res 1.0 --test_iterations 30000 --save_iterations 30000
done

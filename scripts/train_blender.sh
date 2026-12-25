#!/usr/bin/env bash
# Reproduce the 30k ATW-GS base checkpoints used by PMT-GS (Blender / NeRF Synthetic).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT/data/nerf_synthetic}"
OUT_ROOT="${OUT_ROOT:-$ROOT/output/T1_x1}"
export PYTHONUNBUFFERED=1
SCENES="${SCENES:-chair drums ficus hotdog lego materials mic ship}"
for scene in $SCENES; do
  echo "=== training $scene -> $OUT_ROOT/$scene ==="
  python "$ROOT/train.py" \
    -m "$OUT_ROOT/$scene" -s "$DATA_ROOT/$scene" \
    --eval --white_background --hybrid_window \
    --train_res 1.0 --test_iterations 30000 --save_iterations 30000
done

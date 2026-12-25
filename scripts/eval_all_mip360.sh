#!/usr/bin/env bash
# Evaluate M0 (ATW-GS) and final PMT-GS for all nine Mip-NeRF 360 scenes.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT/data/mipnerf360}"
MODEL_ROOT="${MODEL_ROOT:-$ROOT/output/T3a_x1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/results/eval/mip360}"
SCENES="${SCENES:-bicycle bonsai counter flowers garden kitchen room stump treehill}"
export PYTHONUNBUFFERED=1
for scene in $SCENES; do
  for method in atw pmt; do
    python "$ROOT/tools/eval_mip360.py" --scene "$scene" --data-root "$DATA_ROOT" \
      --model-dir "$MODEL_ROOT/$scene" --method "$method" --lpips \
      --output "$OUTPUT_ROOT/${scene}_${method}.json"
  done
done
python "$ROOT/tools/summarize_eval.py" "$OUTPUT_ROOT" --output "$OUTPUT_ROOT/summary.csv"

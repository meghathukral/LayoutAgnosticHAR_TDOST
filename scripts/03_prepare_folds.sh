#!/usr/bin/env bash
# 03_prepare_folds.sh
#
# Stage 3: split each house into the train/val/test folds the experiments read.
#
# Writes ./folds/pre-segmented/<house>-fold_<n>_<split>_<variant>_<encoder>.npy
#
# Usage:
#   bash scripts/03_prepare_folds.sh                               # tdost_temporal, distilroberta
#   bash scripts/03_prepare_folds.sh tdost_basic all-distilroberta-v1 aruba milan

set -euo pipefail
cd "$(dirname "$0")/.."

VARIANT="${1:-tdost_temporal}"; shift || true
ENCODER="${1:-all-distilroberta-v1}"; shift || true
DATASETS=("$@")
if [ ${#DATASETS[@]} -eq 0 ]; then DATASETS=(aruba milan cairo kyoto7); fi

case "$VARIANT" in
  tdost_llm|tdost_llm_temporal) SCRIPT_PATH="generate_folds/prepare_folds_gpt.py" ;;
  tdost_basic|tdost_temporal)         SCRIPT_PATH="generate_folds/prepare_folds.py" ;;
  *) echo "  ✗ unknown variant '${VARIANT}'"; exit 1 ;;
esac

echo "═══════════════════════════════════════════════"
echo "  Stage 3: folds | ${VARIANT} | ${ENCODER}"
echo "  houses: ${DATASETS[*]}"
echo "═══════════════════════════════════════════════"
mkdir -p folds/pre-segmented
python "$SCRIPT_PATH" --datasets "${DATASETS[@]}" \
    --embedding_type "$VARIANT" --sentence_encoder_name "$ENCODER"

echo ""
echo "Done. Next:"
echo "  bash scripts/04_har.sh ${VARIANT} ${ENCODER}                 # within-house"
echo "  bash scripts/05_layout_agnostic_har.sh aruba milan ${VARIANT}  # cross-house"

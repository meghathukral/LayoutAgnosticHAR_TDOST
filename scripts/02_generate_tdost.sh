#!/usr/bin/env bash
# 02_generate_tdost.sh
#
# Stage 2: turn each sensor trigger into a natural-language sentence (the TDOST
# representation) and encode those sentences with a pretrained sentence encoder.
#
# Two template variants are published:
#   tdost_basic    - sensor-trigger sentences
#   tdost_temporal  - sentences that also carry the location context
#
# Writes ./npy/pre-segmented/<house>_embeddings_<variant>_<encoder>.npy
#
# Usage:
#   bash scripts/02_generate_tdost.sh                              # tdost_temporal, distilroberta, 4 houses
#   bash scripts/02_generate_tdost.sh tdost_basic all-distilroberta-v1 aruba milan

set -euo pipefail
cd "$(dirname "$0")/.."

VARIANT="${1:-tdost_temporal}"; shift || true
ENCODER="${1:-all-distilroberta-v1}"; shift || true
DATASETS=("$@")
if [ ${#DATASETS[@]} -eq 0 ]; then DATASETS=(aruba milan cairo kyoto7); fi

case "$VARIANT" in
  tdost_basic)   SCRIPT_PATH="sentence_generation/generate_embeddings_tdost_basic.py" ;;
  tdost_temporal) SCRIPT_PATH="sentence_generation/generate_embeddings_tdost_temporal.py" ;;
  *) echo "  ✗ unknown variant '${VARIANT}' (expected tdost_basic or tdost_temporal)"; exit 1 ;;
esac

echo "═══════════════════════════════════════════════"
echo "  Stage 2: TDOST ${VARIANT} | encoder ${ENCODER}"
echo "  houses: ${DATASETS[*]}"
echo "═══════════════════════════════════════════════"
python "$SCRIPT_PATH" --datasets "${DATASETS[@]}" --sentence_encoder_name "$ENCODER"

echo ""
echo "Done. Next: bash scripts/03_prepare_folds.sh ${VARIANT} ${ENCODER}"
echo ""
echo "For the LLM-generated sentence variant instead, set AZURE_OPENAI_ENDPOINT"
echo "and AZURE_OPENAI_API_KEY, then run sentence_generation/gpt/get_text_gpt.py followed by"
echo "sentence_generation/gpt/generate_embeddings_tdost_basic.py (embedding types tdost_llm / tdost_llm_temporal)."

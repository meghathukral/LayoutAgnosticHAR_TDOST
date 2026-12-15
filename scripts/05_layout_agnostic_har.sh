#!/usr/bin/env bash
# 05_layout_agnostic_har.sh
#
# Stage 5: cross-house transfer. Trains on the SOURCE house and evaluates on
# the TARGET house.
#
# Both methods train on the SOURCE house and test on the TARGET house - the
# target is never trained on. They differ in how the sentence encoder is used:
#   --method naive       sentence encoder frozen; fit a BiLSTM/ConvLSTM over
#                        the precomputed embeddings from stage 2
#   --method finetuning  train the sentence encoder itself instead of using
#                        frozen embeddings; sentences are tokenised on the fly
#                        and mean-pooled into a linear classifier
#
# Tuned lr/wd come from cfg/hyperparameters.yaml, keyed by the SOURCE house.
#
# Usage:
#   bash scripts/05_layout_agnostic_har.sh                           # aruba -> milan
#   bash scripts/05_layout_agnostic_har.sh aruba milan tdost_temporal naive 1

set -euo pipefail
cd "$(dirname "$0")/.."

SOURCE="${1:-aruba}"
TARGET="${2:-milan}"
VARIANT="${3:-tdost_temporal}"
METHOD="${4:-naive}"
FOLD="${5:-1}"
ENCODER="${6:-all-distilroberta-v1}"
CLASSIFIER="${7:-bilstm}"

if [ "$SOURCE" = "$TARGET" ]; then
  echo "  ✗ source and target must differ (the code returns early otherwise)"; exit 1
fi

for h in "$SOURCE" "$TARGET"; do
  f="folds/pre-segmented/${h}-fold_${FOLD}_test_${VARIANT}_${ENCODER}.npy"
  if [ ! -f "$f" ]; then
    echo "  ✗ folds missing at ${f} - run scripts/03_prepare_folds.sh first"; exit 1
  fi
done

LR=$(python scripts/_lookup_hp.py layout_agnostic_har "$METHOD" "$VARIANT" "$SOURCE" "$ENCODER" "$CLASSIFIER" lr 2>/dev/null || echo "from cfg")
WD=$(python scripts/_lookup_hp.py layout_agnostic_har "$METHOD" "$VARIANT" "$SOURCE" "$ENCODER" "$CLASSIFIER" wd 2>/dev/null || echo "from cfg")

echo "═══════════════════════════════════════════════"
echo "  Stage 5: cross-house transfer"
echo "  ${SOURCE} -> ${TARGET}   tdost=${VARIANT}  method=${METHOD}"
echo "  fold=${FOLD}  encoder=${ENCODER}  classifier=${CLASSIFIER}"
echo "  lr=${LR}  wd=${WD}   (read from cfg/hyperparameters.yaml)"
echo "═══════════════════════════════════════════════"
python layout_agnostic_har/evaluate_with_classifier.py \
    --pre_dataset "$SOURCE" --dataset "$TARGET" \
    --fold "$FOLD" --embedding_type "$VARIANT" --method "$METHOD" \
    --sentence_encoder_name "$ENCODER" --classifier_model "$CLASSIFIER"

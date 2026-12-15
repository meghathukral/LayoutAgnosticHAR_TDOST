#!/usr/bin/env bash
# 04_har.sh
#
# Stage 4: within-house activity recognition. Trains and evaluates the
# classifier on a single house.
#
# Tuned learning rate and weight decay are read from cfg/hyperparameters.yaml
# by the experiment code itself, so you do not pass them here.
#
# Usage:
#   bash scripts/04_har.sh                                  # aruba, tdost_temporal, fold 1
#   bash scripts/04_har.sh milan tdost_temporal all-distilroberta-v1 bilstm 2

set -euo pipefail
cd "$(dirname "$0")/.."

DATASET="${1:-aruba}"
VARIANT="${2:-tdost_temporal}"
ENCODER="${3:-all-distilroberta-v1}"
CLASSIFIER="${4:-bilstm}"
FOLD="${5:-1}"

DATA="folds/pre-segmented/${DATASET}-fold_${FOLD}_test_${VARIANT}_${ENCODER}.npy"
if [ ! -f "$DATA" ]; then
  echo "  ✗ folds missing at ${DATA} - run scripts/03_prepare_folds.sh first"; exit 1
fi

LR=$(python scripts/_lookup_hp.py in_domain_har naive "$VARIANT" "$DATASET" "$ENCODER" "$CLASSIFIER" lr 2>/dev/null || echo "from cfg")
WD=$(python scripts/_lookup_hp.py in_domain_har naive "$VARIANT" "$DATASET" "$ENCODER" "$CLASSIFIER" wd 2>/dev/null || echo "from cfg")

echo "═══════════════════════════════════════════════"
echo "  Stage 4: within-house HAR"
echo "  house=${DATASET}  tdost=${VARIANT}  encoder=${ENCODER}"
echo "  classifier=${CLASSIFIER}  fold=${FOLD}  lr=${LR}  wd=${WD}"
echo "═══════════════════════════════════════════════"
python in_domain_har/evaluate_with_classifier.py \
    --dataset "$DATASET" --fold "$FOLD" \
    --embedding_type "$VARIANT" \
    --sentence_encoder_name "$ENCODER" \
    --classifier_model "$CLASSIFIER"

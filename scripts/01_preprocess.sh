#!/usr/bin/env bash
# 01_preprocess.sh
#
# Stage 1: merge each house's activity labels into the shared label space, so
# that houses with different activity vocabularies become comparable.
#
# Reads  ./npy/pre-segmented/<house>-y.npy   (produced by DeepCASAS data.py)
# Writes ./npy/pre-segmented/<house>-global_labels.npy
#
# Usage:
#   bash scripts/01_preprocess.sh                      # aruba milan cairo
#   bash scripts/01_preprocess.sh aruba milan kyoto7

set -euo pipefail
cd "$(dirname "$0")/.."

DATASETS=("$@")
if [ ${#DATASETS[@]} -eq 0 ]; then DATASETS=(aruba milan cairo); fi

for ds in "${DATASETS[@]}"; do
  if [ ! -f "npy/pre-segmented/${ds}-y.npy" ]; then
    echo "  ✗ npy/pre-segmented/${ds}-y.npy missing - see scripts/00_download_data.sh"
    exit 1
  fi
done

echo "═══════════════════════════════════════════════"
echo "  Stage 1: merging labels for: ${DATASETS[*]}"
echo "═══════════════════════════════════════════════"
python data_preprocess/merge_classes.py --datasets "${DATASETS[@]}"

echo ""
echo "Done. Next: bash scripts/02_generate_tdost.sh"

#!/usr/bin/env bash
# quickstart.sh
#
# End-to-end Aruba -> Milan cross-house transfer, the headline TDOST setting.
# Runs stages 1-3 to build the representation, then stage 5 to transfer.
#
# Assumes the CASAS raw data and the DeepCASAS per-activity arrays are already
# in place; see scripts/00_download_data.sh.
#
# Usage:
#   bash scripts/quickstart.sh                   # aruba -> milan, TDOST tdost_temporal, fold 1
#   bash scripts/quickstart.sh aruba cairo tdost_basic 2

set -euo pipefail
cd "$(dirname "$0")/.."

SOURCE="${1:-aruba}"
TARGET="${2:-milan}"
VARIANT="${3:-tdost_temporal}"
FOLD="${4:-1}"
ENCODER="all-distilroberta-v1"

echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║  TDOST end-to-end                                             ║"
echo "║  ${SOURCE} -> ${TARGET}   TDOST ${VARIANT}   fold ${FOLD}"
echo "╚═══════════════════════════════════════════════════════════════╝"

bash scripts/01_preprocess.sh       "${SOURCE}" "${TARGET}"
bash scripts/02_generate_tdost.sh   "${VARIANT}" "${ENCODER}" "${SOURCE}" "${TARGET}"
bash scripts/03_prepare_folds.sh    "${VARIANT}" "${ENCODER}" "${SOURCE}" "${TARGET}"
bash scripts/05_layout_agnostic_har.sh "${SOURCE}" "${TARGET}" "${VARIANT}" naive "${FOLD}"

echo ""
echo "All stages complete."
echo "Per-epoch logs and the best checkpoint are written under"
echo "  layout_agnostic_har/saved_logs/  and  layout_agnostic_har/models/ ."

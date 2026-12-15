#!/usr/bin/env bash
# 00_download_data.sh
#
# TDOST uses four CASAS smart-home datasets. They cannot be downloaded
# automatically - the archive requires you to accept its terms - so this script
# prints what to fetch and then checks whether it landed where the
# preprocessing expects it.

set -uo pipefail
cd "$(dirname "$0")/.."

cat <<'EOF'

TDOST - Step 00 / 05
====================

1. Download these four houses from the CASAS archive:

     https://casas.wsu.edu/datasets/

     Aruba, Milan, Cairo, Kyoto7

   Place each house's raw event log under  ./dataset/<house>/ .

2. Convert the raw event logs into per-activity arrays.

   This first step follows DeepCASAS, and the script that does it is
   Daniele Liciotti's code rather than ours, so it is NOT redistributed
   here. Take data.py from:

     https://github.com/danielelic/deep-casas

   and run it so that it writes  ./npy/pre-segmented/<house>-x.npy  and
   <house>-y.npy .  Everything after this point is in this repository.

EOF

echo "Checking for raw data..."
for ds in aruba milan cairo kyoto7; do
  if [ -d "dataset/${ds}" ]; then
    n=$(find "dataset/${ds}" -type f | wc -l)
    echo "  dataset/${ds}/        ✓ (${n} files)"
  else
    echo "  dataset/${ds}/        ✗ missing"
  fi
done

echo ""
echo "Checking for the per-activity arrays the pipeline consumes..."
missing=0
for ds in aruba milan cairo kyoto7; do
  for arr in y x_sensor x_value x_time; do
    if [ -f "npy/pre-segmented/${ds}-${arr}.npy" ]; then
      echo "  npy/pre-segmented/${ds}-${arr}.npy    ✓"
    else
      echo "  npy/pre-segmented/${ds}-${arr}.npy    ✗ missing"
      missing=1
    fi
  done
done
if [ "$missing" = "1" ]; then
  echo ""
  echo "  Some arrays are missing. Stage 2 reads -x_sensor / -x_value / -x_time,"
  echo "  which is the split form of DeepCASAS's packed -x.npy. See the README."
fi

cat <<'EOF'

Once both checks pass, continue with:
  bash scripts/quickstart.sh                 # Aruba -> Milan, end to end
  bash scripts/01_preprocess.sh              # or run the stages one at a time

EOF

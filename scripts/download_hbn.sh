#!/usr/bin/env bash
# Download the HBN-EEG Release 11 mini set (100 Hz, BDF) to data/hbn/R11_mini_L100_bdf.
# Needs the AWS CLI. The bucket is public, so no credentials are used.
set -euo pipefail
SRC="${1:-s3://nmdatasets/NeurIPS25/R11_mini_L100_bdf}"
DEST="data/hbn/R11_mini_L100_bdf"
if ! aws s3 ls "${SRC}/" --no-sign-request >/dev/null 2>&1; then
  echo "Could not list ${SRC}. See data/README.md for other download routes." >&2
  exit 1
fi
mkdir -p "${DEST}"
aws s3 cp --recursive "${SRC}" "${DEST}" --no-sign-request
missing=0
for s in AB678VYW AG788YV9 AM946HJE AY977BZT AZ532KK0 CE912ZXW CM214WFE DL033XRG \
         DT889RT9 DZ794ZVP EV869CPW FN221WW5 FV289RKB FY623ZTE GA890MKA HN206XY3 \
         HP518FUR JL292RYV KM199DXW KW236TN7; do
  f="${DEST}/sub-NDAR${s}/eeg/sub-NDAR${s}_task-RestingState_eeg.bdf"
  [ -f "$f" ] || { echo "missing: $f" >&2; missing=1; }
done
[ "$missing" -eq 0 ] && echo "All 20 resting-state recordings present in ${DEST}."

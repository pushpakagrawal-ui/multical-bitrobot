#!/usr/bin/env bash
# Run multical intrinsic + extrinsic calibration on the extracted frames.
# Usage: ./03_calibrate.sh [fisheye|rational|standard] [extra multical args...]
#   e.g. ./03_calibrate.sh fisheye
#        ./03_calibrate.sh rational --loss huber
#        TAG=rolling ./03_calibrate.sh fisheye --motion_model rolling
# Outputs go to work/calib_<model>[_<TAG>]/ (calibration.json, calibration.pkl, calibration.txt log).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

MODEL="${1:-fisheye}"; shift || true
ENV="${MULTICAL_ENV:-multical}"
IMAGES="${IMAGES:-$HERE/work/images}"
OUT="$HERE/work/calib_${MODEL}${TAG:+_$TAG}"  # TAG=... keeps variants apart, e.g. TAG=rolling
CAMERAS=(left left_front left_eye right right_front right_eye)
MASTER="${MASTER:-left_front}"

case "$MODEL" in
  fisheye)  MODEL_ARGS=(--isFisheye true) ;;
  rational) MODEL_ARGS=(--distortion_model rational) ;;
  standard) MODEL_ARGS=(--distortion_model standard) ;;
  *) echo "unknown model '$MODEL' (fisheye|rational|standard)"; exit 1 ;;
esac

[ -d "$IMAGES/left" ] || { echo "no images in $IMAGES, run 02_select_extract.py first"; exit 1; }
mkdir -p "$OUT"

CONDA_BASE="${CONDA_BASE:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")}"
source "$CONDA_BASE/etc/profile.d/conda.sh"
export PYTHONNOUSERSITE=1  # keep ~/.local packages out of the env
conda activate "$ENV"

set -x
multical calibrate \
  --image_path "$IMAGES" \
  --output_path "$OUT" \
  --boards "$HERE/charuco_12x9.yaml" \
  --cameras "${CAMERAS[@]}" \
  --master "$MASTER" \
  --limit_images 100000 \
  --limit_intrinsic 100 \
  --low_memory true \
  --num_threads "${NUM_THREADS:-8}" \
  "${MODEL_ARGS[@]}" \
  "$@"

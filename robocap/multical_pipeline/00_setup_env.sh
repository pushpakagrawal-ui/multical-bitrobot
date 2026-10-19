#!/usr/bin/env bash
# Create a conda env that can run multical.
#   - multical uses the legacy cv2.aruco API (CharucoBoard_create), removed in OpenCV 4.7+
#   - multical uses np.bool, removed in numpy 1.24
# Usage: ./00_setup_env.sh [env_name] [multical_repo]
set -euo pipefail

ENV="${1:-multical}"
REPO="${2:-/home/pushpak/multical}"

CONDA_BASE="${CONDA_BASE:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")}"
source "$CONDA_BASE/etc/profile.d/conda.sh"
export PYTHONNOUSERSITE=1  # keep ~/.local packages out of the env

if conda env list | awk '{print $1}' | grep -qx "$ENV"; then
  echo "conda env '$ENV' already exists, updating packages"
else
  conda create -y -n "$ENV" python=3.10
fi
conda activate "$ENV"

pip install \
  "numpy==1.23.5" \
  "opencv-contrib-python==4.6.0.66" \
  "numba==0.56.4" \
  pyyaml tqdm

pip install -e "$REPO"

python - <<'EOF'
import cv2, numpy, multical
print("cv2", cv2.__version__, "numpy", numpy.__version__)
assert hasattr(cv2.aruco, "CharucoBoard_create"), "legacy aruco API missing"
print("multical OK:", multical.__file__)
EOF

echo "Done. Activate with: conda activate $ENV"

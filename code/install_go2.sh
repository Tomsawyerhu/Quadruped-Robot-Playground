#!/usr/bin/env bash
# Run from the code directory on Linux. No sudo and no changes to the system interpreter.
set -euo pipefail
: "${GO2_ROOT:?Set GO2_ROOT to an absolute writable path}"
case "$GO2_ROOT" in /*) ;; *) echo 'Use an absolute GO2_ROOT path' >&2; exit 2;; esac
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || { echo "Requires Linux x86_64" >&2; exit 2; }
for tool in git python3.10 curl; do command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 2; }; done
lab="$GO2_ROOT/IsaacLab"
rev=21f7136325136ca3f6ca4e0a8125edffe5c24f7e
mkdir -p "$GO2_ROOT"
if [[ ! -e "$lab" ]]; then
    git clone --branch v2.1.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git "$lab"
fi
[[ $(git -C "$lab" rev-parse HEAD) == "$rev" ]] || { echo 'Expected a clean Isaac Lab v2.1.0 checkout. Choose another GO2_ROOT.' >&2; exit 2; }
git -C "$lab" diff --quiet HEAD -- source || { echo 'Existing Isaac Lab source has local edits' >&2; exit 2; }
if [[ ! -d "$GO2_ROOT/.venv" ]]; then python3.10 -m venv "$GO2_ROOT/.venv"; fi
source "$GO2_ROOT/.venv/bin/activate"
python -c 'import sys; assert sys.version_info[:2] == (3, 10)'
python -m pip install --upgrade pip
python -m pip install 'setuptools==80.9.0' wheel 'toml==0.10.2'
python -m pip install 'torch==2.5.1' 'torchvision==0.20.1' --index-url https://download.pytorch.org/whl/cu121
python -m pip install 'isaacsim[all,extscache]==4.5.0.0' --extra-index-url https://pypi.nvidia.com \
    'numpy==1.26.4' 'opencv-python==4.11.0.86' 'pillow==11.0.0'
python -m pip install --no-build-isolation \
    -e "$lab/source/isaaclab" -e "$lab/source/isaaclab_assets" \
    -e "$lab/source/isaaclab_tasks" -e "$lab/source/isaaclab_rl[rsl-rl]" \
    'numpy==1.26.4' 'pin==2.7.0' 'warp-lang==1.5.0' 'onnxruntime==1.23.2' \
    'gymnasium==1.4.0' 'protobuf==4.25.9' 'huggingface-hub' 'pillow==11.0.0'
python -m pip check
python - <<'PY'
from importlib.metadata import version
for name in ['isaacsim','isaaclab','torch','torchvision','numpy','onnxruntime','gymnasium']:
    print(name, version(name))
PY

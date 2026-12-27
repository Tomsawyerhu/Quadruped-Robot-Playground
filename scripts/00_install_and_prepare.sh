#!/usr/bin/env bash
# End-to-end environment installation and 108-task asset preparation for QuadrupedCodeBench.
#
# Usage:
#   export GO2_ROOT=/abs/path/to/quadruped_assets
#   bash scripts/00_install_and_prepare.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
: "${GO2_ROOT:?Set GO2_ROOT to an absolute writable directory (no spaces) for IsaacLab, .venv, and scenes}"

echo "[1/3] Validating bundled 108-task catalog and USD layer SHA-256 checksums..."
python3 "${REPO_ROOT}/code/prepare_go2.py" --check-package

echo "[2/3] Installing Isaac Lab v2.1.0, Isaac Sim 4.5.0.0, and Python 3.10 runtime under ${GO2_ROOT}..."
(
  cd "${REPO_ROOT}/code"
  GO2_ROOT="${GO2_ROOT}" bash install_go2.sh
)

echo "[3/3] Downloading and verifying 12 UrbanVerse scenes, 109 task layers, and Unitree Go2 policy..."
source "${GO2_ROOT}/.venv/bin/activate"
python "${REPO_ROOT}/code/prepare_go2.py" --root "${GO2_ROOT}"

echo "Setup complete. Activate the runtime with: source \"${GO2_ROOT}/.venv/bin/activate\""

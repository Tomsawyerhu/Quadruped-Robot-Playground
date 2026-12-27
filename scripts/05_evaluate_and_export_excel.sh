#!/usr/bin/env bash
# Offline Evaluation, Failure Taxonomy, IoU Sensitivity, and 6-Sheet Excel Reproduction.
#
# Expects a directory containing `./trajectories/` and `./ablation_3seeds_manifest.json`
# (automatically symlinked or copied from code/data/ablation_3seeds_manifest.json if absent),
# computes all paper metrics from raw episode logs, and generates:
#   - metrics_summary.json
#   - QuadrupedCodeBench_Evaluation_Summary.xlsx (Sheets 1-6)
#
# Usage:
#   bash scripts/05_evaluate_and_export_excel.sh /path/to/evaluation_workspace
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
EVAL_DIR="${1:-${REPO_ROOT}}"
EVAL_DIR="$(cd "${EVAL_DIR}" && pwd -P)"

if [[ ! -d "${EVAL_DIR}/trajectories" ]]; then
  echo "Expected ${EVAL_DIR}/trajectories directory containing the evaluated trajectory groups." >&2
  exit 2
fi

if [[ ! -f "${EVAL_DIR}/ablation_3seeds_manifest.json" ]]; then
  cp "${REPO_ROOT}/code/data/ablation_3seeds_manifest.json" "${EVAL_DIR}/ablation_3seeds_manifest.json"
fi

cp "${REPO_ROOT}/code/evaluate_and_build_excel.py" "${EVAL_DIR}/evaluate_and_build_excel.py"
(
  cd "${EVAL_DIR}"
  python3 evaluate_and_build_excel.py
)

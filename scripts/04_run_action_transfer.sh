#!/usr/bin/env bash
# Experiment 4 (Paper Section 6.3 / Table 5 / Sheet 4):
# Cross-Paradigm Transfer to Action-as-Policy under ReAct across the 3 API models.
#
# Equips Action-as-Policy with identical On-demand Zoom (--action-hires-zoom) and
# Incremental Map (--action-bev-map) tools without Submission Guard (as moving and
# submitting already occur on separate turns in Action-as-Policy).
#
# Usage:
#   export GO2_ROOT=/abs/path/to/quadruped_assets
#   export TERRA_API_KEY=...
#   export BAILIAN_API_KEY=...
#   export DEEPSEEK_API_KEY=...
#   bash scripts/04_run_action_transfer.sh
#
# Optional overrides:
#   MODELS="terra flash deepseek"
#   TASKS="all"
#   JOBS=4
#   OUTPUT_ROOT="./runs/exp4_action_transfer"
#   DRY_RUN=1
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONPATH="${REPO_ROOT}/code:${REPO_ROOT}:${PYTHONPATH:-}"

MODELS="${MODELS:-terra flash deepseek}"
TASKS="${TASKS:-all}"
JOBS="${JOBS:-4}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/runs/exp4_action_transfer}"
DRY_RUN="${DRY_RUN:-0}"

EXTRA_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  EXTRA_ARGS+=(--dry-run)
else
  : "${GO2_ROOT:?Set GO2_ROOT to the prepared asset directory (or set DRY_RUN=1)}"
  EXTRA_ARGS+=(--root "${GO2_ROOT}")
fi

for model in ${MODELS}; do
  run_dir="${OUTPUT_ROOT}/${model}__react__action_zoom_map"
  echo "=== [Exp 4: Transfer to Action-as-Policy] model=${model} harness=react mode=Action+Zoom+Map tasks=${TASKS} ==="
  python3 "${REPO_ROOT}/code/run_go2.py" \
    --model "${model}" \
    --harness react \
    --agent-mode action \
    --visual-mode automatic \
    --action-hires-zoom \
    --action-bev-map \
    --task "${TASKS}" \
    --jobs "${JOBS}" \
    --output "${run_dir}" \
    "${EXTRA_ARGS[@]}"
done

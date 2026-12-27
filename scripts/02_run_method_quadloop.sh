#!/usr/bin/env bash
# Experiment 2 (Paper Section 6.1 / Table 3 / Sheet 2):
# Method Comparison — Code-as-Policy + QuadLoop across the 3 API models (GPT-6.1-Terra,
# Qwen3.8-Flash, DeepSeek-Flash) and both harnesses (ReAct, Codex) on all 108 tasks.
#
# QuadLoop enables all three runtime modules on top of Code-as-Policy:
#   1. On-demand Zoom   (--segment-hires-zoom)
#   2. Incremental Map  (--segment-bev-map)
#   3. Submission Guard (--segment-submit-guard)
#
# Usage:
#   export GO2_ROOT=/abs/path/to/quadruped_assets
#   export TERRA_API_KEY=...
#   export BAILIAN_API_KEY=...
#   export DEEPSEEK_API_KEY=...
#   bash scripts/02_run_method_quadloop.sh
#
# Optional overrides:
#   MODELS="terra flash deepseek"
#   HARNESSES="react codex"
#   TASKS="all"
#   JOBS=4
#   OUTPUT_ROOT="./runs/exp2_method_quadloop"
#   DRY_RUN=1
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONPATH="${REPO_ROOT}/code:${REPO_ROOT}:${PYTHONPATH:-}"

MODELS="${MODELS:-terra flash deepseek}"
HARNESSES="${HARNESSES:-react codex}"
TASKS="${TASKS:-all}"
JOBS="${JOBS:-4}"
CODEX_BIN="${CODEX_BIN:-codex}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/runs/exp2_method_quadloop}"
DRY_RUN="${DRY_RUN:-0}"

EXTRA_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  EXTRA_ARGS+=(--dry-run)
else
  : "${GO2_ROOT:?Set GO2_ROOT to the prepared asset directory (or set DRY_RUN=1)}"
  EXTRA_ARGS+=(--root "${GO2_ROOT}")
fi

for model in ${MODELS}; do
  for harness in ${HARNESSES}; do
    run_dir="${OUTPUT_ROOT}/${model}__${harness}__quadloop"
    echo "=== [Exp 2: QuadLoop] model=${model} harness=${harness} tasks=${TASKS} ==="
    python3 "${REPO_ROOT}/code/run_go2.py" \
      --model "${model}" \
      --harness "${harness}" \
      --agent-mode segment \
      --visual-mode automatic \
      --segment-max-fpv-views 1 \
      --segment-hires-zoom \
      --segment-bev-map \
      --segment-submit-guard \
      --task "${TASKS}" \
      --jobs "${JOBS}" \
      --codex-bin "${CODEX_BIN}" \
      --output "${run_dir}" \
      "${EXTRA_ARGS[@]}"
  done
done

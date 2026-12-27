#!/usr/bin/env bash
# Experiment 1 (Paper Section 4 / Table 2 / Sheet 1):
# LLM Evaluation across 5 models x 2 agent harnesses (ReAct, Codex) x 2 interaction paradigms
# (Action-as-Policy vs. Code-as-Policy) on all 108 QuadrupedCodeBench tasks (2,160 episodes).
#
# Usage:
#   export GO2_ROOT=/abs/path/to/quadruped_assets
#   export TERRA_API_KEY=...
#   export BAILIAN_API_KEY=...
#   export DEEPSEEK_API_KEY=...
#   bash scripts/01_run_llm_evaluation.sh
#
# Optional overrides:
#   MODELS="terra flash deepseek qwen4 gemma"
#   HARNESSES="react codex"
#   PARADIGMS="action segment"
#   TASKS="all"           # or comma-separated IDs, e.g. "Path-01,Search-10,QA-06"
#   JOBS=4                # parallel episode workers
#   OUTPUT_ROOT="./runs/exp1_llm_evaluation"
#   DRY_RUN=1             # validate deployment plans without starting Isaac Sim or API calls
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONPATH="${REPO_ROOT}/code:${REPO_ROOT}:${PYTHONPATH:-}"

MODELS="${MODELS:-terra flash deepseek qwen4 gemma}"
HARNESSES="${HARNESSES:-react codex}"
PARADIGMS="${PARADIGMS:-action segment}"
TASKS="${TASKS:-all}"
JOBS="${JOBS:-4}"
CODEX_BIN="${CODEX_BIN:-codex}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/runs/exp1_llm_evaluation}"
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
    for mode in ${PARADIGMS}; do
      if [[ "${mode}" == "action" ]]; then
        tag="action_as_policy"
        MODE_ARGS=(--agent-mode action --visual-mode automatic)
      elif [[ "${mode}" == "segment" ]]; then
        tag="code_as_policy"
        MODE_ARGS=(--agent-mode segment --visual-mode automatic --segment-max-fpv-views 1)
      else
        echo "Unsupported paradigm: ${mode}" >&2
        exit 2
      fi

      run_dir="${OUTPUT_ROOT}/${model}__${harness}__${tag}"
      echo "=== [Exp 1: LLM Evaluation] model=${model} harness=${harness} paradigm=${tag} tasks=${TASKS} ==="
      python3 "${REPO_ROOT}/code/run_go2.py" \
        --model "${model}" \
        --harness "${harness}" \
        "${MODE_ARGS[@]}" \
        --task "${TASKS}" \
        --jobs "${JOBS}" \
        --codex-bin "${CODEX_BIN}" \
        --output "${run_dir}" \
        "${EXTRA_ARGS[@]}"
    done
  done
done

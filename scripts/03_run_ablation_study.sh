#!/usr/bin/env bash
# Experiment 3 (Paper Section 6.2 / Table 4 / Sheet 3 & Appendix Balanced 50-Task Subsets):
# Leave-One-Out Component Ablation Study of QuadLoop under ReAct across the 3 API models:
#   - wo_map   : On-demand Zoom + Submission Guard       (--no-segment-bev-map)
#   - wo_zoom  : Incremental Map + Submission Guard      (--no-segment-hires-zoom)
#   - wo_guard : On-demand Zoom + Incremental Map        (--no-segment-submit-guard, i.e. Code+Zoom+Map)
#
# By default, runs on all 108 tasks (TASKS=all). To run on one or more of the three balanced
# 50-task subsets from code/data/ablation_3seeds_manifest.json (seeds 42, 123, 2026), set:
#   SUBSET_SEEDS="42 123 2026" bash scripts/03_run_ablation_study.sh
#
# Usage:
#   export GO2_ROOT=/abs/path/to/quadruped_assets
#   export TERRA_API_KEY=...
#   export BAILIAN_API_KEY=...
#   export DEEPSEEK_API_KEY=...
#   bash scripts/03_run_ablation_study.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONPATH="${REPO_ROOT}/code:${REPO_ROOT}:${PYTHONPATH:-}"

MODELS="${MODELS:-terra flash deepseek}"
VARIANTS="${VARIANTS:-wo_map wo_zoom wo_guard}"
TASKS="${TASKS:-all}"
SUBSET_SEEDS="${SUBSET_SEEDS:-}"
JOBS="${JOBS:-4}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/runs/exp3_ablation_react}"
DRY_RUN="${DRY_RUN:-0}"

EXTRA_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  EXTRA_ARGS+=(--dry-run)
else
  : "${GO2_ROOT:?Set GO2_ROOT to the prepared asset directory (or set DRY_RUN=1)}"
  EXTRA_ARGS+=(--root "${GO2_ROOT}")
fi

run_variant() {
  local model="$1"
  local variant="$2"
  local seed_arg="$3"
  local suffix=""
  local SEED_FLAGS=()

  if [[ -n "${seed_arg}" ]]; then
    suffix="__seed${seed_arg}"
    SEED_FLAGS=(--task subset --subset-seed "${seed_arg}")
  else
    SEED_FLAGS=(--task "${TASKS}")
  fi

  local ABLATION_FLAGS=()
  case "${variant}" in
    wo_map)
      ABLATION_FLAGS=(--no-segment-bev-map --segment-hires-zoom --segment-submit-guard)
      ;;
    wo_zoom)
      ABLATION_FLAGS=(--segment-bev-map --no-segment-hires-zoom --segment-submit-guard)
      ;;
    wo_guard)
      ABLATION_FLAGS=(--segment-bev-map --segment-hires-zoom --no-segment-submit-guard)
      ;;
    quadloop)
      ABLATION_FLAGS=(--segment-bev-map --segment-hires-zoom --segment-submit-guard)
      ;;
    *)
      echo "Unknown ablation variant: ${variant}" >&2
      exit 2
      ;;
  esac

  local run_dir="${OUTPUT_ROOT}/${model}__react__${variant}${suffix}"
  echo "=== [Exp 3: Ablation] model=${model} variant=${variant} seed=${seed_arg:-full108} ==="
  python3 "${REPO_ROOT}/code/run_go2.py" \
    --model "${model}" \
    --harness react \
    --agent-mode segment \
    --visual-mode automatic \
    --segment-max-fpv-views 1 \
    "${ABLATION_FLAGS[@]}" \
    "${SEED_FLAGS[@]}" \
    --jobs "${JOBS}" \
    --output "${run_dir}" \
    "${EXTRA_ARGS[@]}"
}

for model in ${MODELS}; do
  for variant in ${VARIANTS}; do
    if [[ -n "${SUBSET_SEEDS}" ]]; then
      for seed in ${SUBSET_SEEDS}; do
        run_variant "${model}" "${variant}" "${seed}"
      done
    else
      run_variant "${model}" "${variant}" ""
    fi
  done
done

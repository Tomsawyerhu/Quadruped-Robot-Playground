# QuadrupedCodeBench & QuadLoop

Official benchmark suite, simulation runtime, and evaluation framework for **QuadrupedCodeBench** (108 physically grounded quadruped robot control tasks across 12 outdoor/semi-outdoor environments) and **QuadLoop** (a harness-agnostic perception, spatial-memory, and submission-verification runtime for quadruped robot agents).

---

## Table of Contents

1. [Overview](#1-overview)
2. [Repository Structure](#2-repository-structure)
3. [System Requirements](#3-system-requirements)
4. [Installation & Asset Preparation](#4-installation--asset-preparation)
5. [Model & Harness Configuration](#5-model--harness-configuration)
6. [Sanity Checks & Single-Episode Runs](#6-sanity-checks--single-episode-runs)
7. [Reproducing All Paper Experiments](#7-reproducing-all-paper-experiments)
   - [Experiment 1: LLM Evaluation (Action-as-Policy vs. Code-as-Policy)](#experiment-1-llm-evaluation-action-as-policy-vs-code-as-policy)
   - [Experiment 2: Method Comparison (Code-as-Policy vs. QuadLoop)](#experiment-2-method-comparison-code-as-policy-vs-quadloop)
   - [Experiment 3: QuadLoop Component Ablation Study & 3-Seed Subsets](#experiment-3-quadloop-component-ablation-study--3-seed-subsets)
   - [Experiment 4: Cross-Paradigm Transfer to Action-as-Policy](#experiment-4-cross-paradigm-transfer-to-action-as-policy)
8. [Offline Metric Computation & 6-Sheet Excel Reproduction](#8-offline-metric-computation--6-sheet-excel-reproduction)
9. [Benchmark Tasks, Scoring Rules, and Safety Metrics](#9-benchmark-tasks-scoring-rules-and-safety-metrics)
10. [Acknowledgments](#10-acknowledgments)

---

## 1. Overview

**QuadrupedCodeBench** evaluates multimodal LLM agents controlling a simulated **Unitree Go2** quadruped robot driven by an ONNX locomotion policy (`unitree_rl_lab`, 5 ms physics step, 20 ms policy control step) inside NVIDIA Isaac Sim 4.5 and Isaac Lab v2.1.0 across 12 diverse street, plaza, alley, construction, and park environments:

- **108 Canonical Tasks across 5 Task Families**:
  - **Path Planning (`Path-01` .. `Path-24`)**: Obstacle detouring and goal-zone navigation (`0.45 m` radius), reporting Success Rate (`SR`) and Path Efficiency (`Eff.` / SPL).
  - **Ordered Visit (`Order-01` .. `Order-24`)**: Multi-waypoint ordered traversal (`A -> B -> C`, `0.40 m` radius without premature credit), reporting `SR` and Ordered Waypoint Hit Rate (`Hit`).
  - **Target Search (`Search-01` .. `Search-24`)**: Locating initially hidden targets and capturing a single unobstructed frontal first-person photograph verified by range, pixel size, distance-normalized area coverage ($\ge 0.60$), $64\times64$ silhouette shape IoU ($\ge 0.55$), and tag visibility ($\ge 12$ px on tagged targets), reporting `SR`, `Model Seen`, and `Camera Seen`.
  - **Spatial QA (`QA-01` .. `QA-24`)**: Embodied visual reading and multi-view spatial reasoning (5-digit sign codes + attributes, left-to-right color-shape symbol sequences, relative spatial selection + native material color, and menu reading), reporting `SR`.
  - **Scene Inspection (`Inspection-01` .. `Inspection-12`)**: Long-horizon urban patrol identifying 3 to 5 scene anomalies (42 total anomalies across 12 routes, including dynamic fire/smoke plumes, leaking hydrants, fallen vehicles, roadblocks, and injured pedestrians) in a single structured JSON report, reporting exact-match `SR` and bipartite-matched `Macro-F1`.

- **Two Interaction Paradigms & Two Agent Harnesses**:
  - **Action-as-Policy (`--agent-mode action`)**: Issues one SDK2 robot tool call per LLM turn.
  - **Code-as-Policy (`--agent-mode segment`)**: Writes an executable top-level Python program per turn (up to 8 robot API calls per program, sharing the same 100-step robot API budget) executed inside an isolated Linux `bubblewrap` + `seccomp` sandbox with persistent `state` (8 KiB JSON) and preloaded `numpy`, `cv2`, and `math`. Following standard visual-context budgeting, only the final first-person frame ($384\times256$) from a multi-action program is automatically returned to the model (`--segment-max-fpv-views 1`).
  - Both paradigms run identically under **ReAct** (`--harness react`, direct Responses API tool loop) and **Codex** (`--harness codex`, Codex CLI `0.177.4` over a task-scoped loopback MCP relay).

- **QuadLoop Runtime**:
  1. **On-demand Zoom (`--segment-hires-zoom` / `--action-hires-zoom`)**: Exposes `robot.zoom(x0, y0, x1, y1)` (normalized coordinates in $[0,1]^2$, span $[0.06, 0.65]$ per axis) to crop regions from the native $1536\times1024$ front camera (capped at $512$ px on the longer side) without moving the robot or consuming robot API budget.
  2. **Incremental Map (`--segment-bev-map` / `--action-bev-map`)**: Projects onboard odometry, IMU yaw, and body-frame 3D LiDAR ($z \in [-0.12, 0.85]$ m, $r \in [0.15, 8.0]$ m) onto a start-anchored $10$ cm occupancy grid after every motion, rendering a $384\times384$ top-down map while pruning older map images from conversation history to preserve KV-cache hit rates.
  3. **Submission Guard (`--segment-submit-guard`)**: Blocks `robot.submit_target_image()` and `robot.submit_answer(answer)` if invoked after any motion or posture change within the same Python program (or with malformed arguments), preserving the agent's single submission attempt until it inspects the updated camera frame.

---

## 2. Repository Structure

```text
.
├── README.md
├── code/
│   ├── run_go2.py                     # Unified benchmark runner & process supervisor (--dry-run supported)
│   ├── prepare_go2.py                 # Package SHA-256 verifier & scene/robot/policy installer
│   ├── install_go2.sh                 # Automated Linux installer for Isaac Lab v2.1.0 & Isaac Sim 4.5.0.0
│   ├── serve_local.sh                 # Local GPU inference launcher for Qwen4-35B-A3B-FP8 & Gemma4-26B-A4B-it
│   ├── craftbench_eval_episode.py     # Single-episode Isaac Lab physics & PhysX contact/sensor runner
│   ├── craftbench_eval_specs.py       # Loader & validator for the unified 108-task catalog
│   ├── craftbench_prompts.py          # Public task & protocol prompt builder
│   ├── craftbench_acceptance.py       # Online/offline task judge (Path, Order, Search, QA, Inspection)
│   ├── craftbench_front.py            # Target Search photo judge (size, coverage >= 0.60, shape IoU >= 0.55, tag)
│   ├── craftbench_open_answers.py     # Deterministic open-answer judge for QA tasks
│   ├── craftbench_spatial_answers.py  # Geometric & native-material color judge for Spatial QA tasks
│   ├── craftbench_path_metrics.py     # Reference path length & SPL computation
│   ├── go2_sdk2*.py / go2_directional.py # Unitree Go2 SDK2 motion, posture, odometry, IMU, and 3D LiDAR tools
│   ├── go2_react.py / go2_react_tools.py # ReAct Responses API harness & Action-mode Zoom/Map integration
│   ├── pole_codex_agent.py / go2_codex_tools.py # Codex CLI 0.177.4 MCP relay & full-history loopback adapter
│   ├── segment_tools.py / segment_prompts.py    # Code-as-Policy & QuadLoop runtime integration
│   ├── segment_bev.py                 # Incremental Map (10 cm LiDAR+odometry BEV renderer & history pruner)
│   ├── segment_sandbox.py / segment_worker.py   # Host-worker IPC & Submission Guard enforcement
│   ├── segment_audit.py               # Cryptographic & deterministic offline episode auditor
│   ├── evaluate_and_build_excel.py    # Standalone metric evaluator & 6-sheet Excel workbook generator
│   ├── data/
│   │   ├── task-specs.json            # Unified 108-task English benchmark catalog
│   │   ├── ablation_3seeds_manifest.json # Balanced 50-task manifests for seeds 42, 123, and 2026
│   │   ├── craftbench-manifest.json   # 12 base UrbanVerse scene archive descriptors & SHA-256 digests
│   │   ├── unitree-source.json        # Official Unitree Go2 USD asset descriptors
│   │   ├── source-provenance.json     # Official Unitree RL velocity policy ONNX provenance
│   │   ├── stages.sha256 / package.sha256 # Cryptographic SHA-256 manifests for all scenes and bundled layers
│   │   ├── worlds/*.usda              # 12 world USD layers
│   │   └── tasks/*.usda               # 109 task USD layers + tasks/native_extended_assets/ custom props
│   ├── replay/                        # Trajectory video & sensor replay utilities
│   └── tests/                         # Offline unit test suite (prompts, grading, harnesses, QuadLoop, sandbox)
├── quadbench/
│   ├── sandbox.py                     # Trusted bubblewrap + seccomp user-namespace launcher
│   └── policy_worker.py               # Seccomp syscall filter & resource-limit bootstrap inside the jail
├── results/
│   ├── QuadrupedCodeBench_Evaluation_Summary.xlsx # Official 6-sheet benchmark & ablation results workbook
│   └── metrics_summary.json           # Machine-readable JSON summary of all evaluated metrics
└── scripts/
    ├── 00_install_and_prepare.sh      # Install Isaac Sim/Lab and prepare all 108-task scenes & Go2 assets
    ├── 01_run_llm_evaluation.sh       # Exp 1: 5 models x 2 harnesses x Action / Code-as-Policy (Table 2)
    ├── 02_run_method_quadloop.sh      # Exp 2: 3 API models x 2 harnesses x QuadLoop (Table 3)
    ├── 03_run_ablation_study.sh       # Exp 3: ReAct QuadLoop ablations (108 tasks & 3-seed 50-task subsets, Table 4)
    ├── 04_run_action_transfer.sh      # Exp 4: ReAct Action-as-Policy + Zoom + Map transfer (Table 5)
    └── 05_evaluate_and_export_excel.sh # Reproduce metrics_summary.json & 6-sheet evaluation Excel workbook
```

---

## 3. System Requirements

- **Operating System**: Linux `x86_64` (Ubuntu 22.04 LTS or 24.04 LTS recommended).
- **GPU & Driver**: NVIDIA RTX GPU (e.g., RTX A6000 / RTX 3090 / RTX 4090) with NVIDIA driver `535.x` or newer and Vulkan ICD (`/usr/share/vulkan/icd.d/nvidia_icd.json`). In our paper setup, two RTX A6000 GPUs run physics/rendering simulation while two RTX A6000 GPUs serve local models.
- **System Packages**:
  - `python3.10` and `python3.10-venv` (for Isaac Sim `4.5.0.0` + Isaac Lab `v2.1.0`)
  - `bubblewrap` (`bwrap`) and `libseccomp2` (required for executing generated Python snippets in Code-as-Policy inside an unprivileged read-only user/PID/network namespace)
  - `git`, `curl`, `ca-certificates`
  ```bash
  sudo apt-get update && sudo apt-get install -y \
    python3.10 python3.10-venv bubblewrap libseccomp2 git curl ca-certificates
  ```
- **Sandbox Python Environment (`GO2_SEGMENT_PYTHON`)**:
  `quadbench/sandbox.py` mounts a system-Python-backed virtual environment (`/usr/bin/python3.x`) read-only into the `bubblewrap` container with `numpy`, `scipy`, and `opencv-python`. Create one if your main environment uses Conda instead of `/usr/bin/python3.10`:
  ```bash
  /usr/bin/python3.10 -m venv /abs/path/to/sandbox-venv
  /abs/path/to/sandbox-venv/bin/pip install --upgrade pip numpy==1.26.4 scipy opencv-python-headless==4.11.0.86
  export GO2_SEGMENT_PYTHON=/abs/path/to/sandbox-venv/bin/python
  ```
- **Codex CLI (for `--harness codex` runs)**:
  Install Codex CLI version **`0.177.4`** and ensure `codex --version` reports `0.177.4` (or pass `--codex-bin /abs/path/to/codex` / `export CODEX_BIN=/abs/path/to/codex`).

---

## 4. Installation & Asset Preparation

### Step 1: Verify Bundled Benchmark Integrity (No GPU Required)

You can verify all 108 task definitions, 109 task USD layers, 12 world USD layers, and custom prop SHA-256 digests immediately after cloning:

```bash
python3 code/prepare_go2.py --check-package
# Output: Package OK: 108 tasks, 109 task layers, 12 world layers.
```

Run the offline unit test suite (200+ tests covering all 108 task prompts, grading rules, photo shape IoU & tag checks, ReAct/Codex full-history parity, and QuadLoop mechanisms):

```bash
python3 -m unittest discover -s code/tests -v
```

### Step 2: Automated Full Installation (Isaac Sim 4.5 + Isaac Lab v2.1.0 + Assets)

Choose an absolute writable path **without spaces** for `GO2_ROOT` (requires ~60 GB free disk space for Isaac Sim, the 12 UrbanVerse scenes, and Unitree Go2 assets):

```bash
export GO2_ROOT=/abs/path/to/quadruped_assets
bash scripts/00_install_and_prepare.sh
```

Or run the individual steps manually:

```bash
# 1. Clone Isaac Lab v2.1.0 and install Isaac Sim 4.5.0.0 + dependencies into $GO2_ROOT/.venv
cd code
GO2_ROOT="$GO2_ROOT" bash install_go2.sh
cd ..

# 2. Activate the Python 3.10 virtual environment
source "$GO2_ROOT/.venv/bin/activate"

# 3. Download and SHA-256 verify all 12 UrbanVerse scenes, Unitree Go2 USD, and RL ONNX policy
python code/prepare_go2.py --root "$GO2_ROOT"

# Optional: verify an existing asset tree without writes or network access
python code/prepare_go2.py --root "$GO2_ROOT" --verify-only
```

### Recommended Runtime Environment Variables

Before launching live simulation episodes on Linux GPU nodes, export:

```bash
source "$GO2_ROOT/.venv/bin/activate"
export GO2_ROOT=/abs/path/to/quadruped_assets
export GO2_SEGMENT_PYTHON="$GO2_ROOT/.venv/bin/python"   # must resolve to /usr/bin/python3.10
export GO2_DEVICE=cpu                                    # keeps PhysX contact & controller state deterministic
export OMNI_KIT_ACCEPT_EULA=YES
export OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA=1
export GO2_EXTRA_KIT_ARGS="--/physics/collisionApproximateCylinders=true"
```

---

## 5. Model & Harness Configuration

`code/run_go2.py` supports all five models evaluated in the paper across `--harness react` and `--harness codex` at temperature `0` (`reasoning_effort="none"`, `thinking=False`, 65,536-token context window, OpenAI-compatible `/v1/responses` wire protocol):

| CLI `--model` | Paper Name | Default Model ID | Default Responses Endpoint | Credential Env Var |
| :--- | :--- | :--- | :--- | :--- |
| `terra` | GPT-6.1-Terra | `gpt-6.1-terra` | `$TERRA_BASE_URL` (default `https://api.openai.com/v1`) | `TERRA_API_KEY` |
| `flash` | Qwen3.8-Flash | `qwen3.8-flash` | `$BAILIAN_BASE_URL` (default `https://dashscope.aliyuncs.com/compatible-mode/v1`) | `BAILIAN_API_KEY` |
| `deepseek` | DeepSeek-Flash | `deepseek-flash` | `$DEEPSEEK_BASE_URL` (default `https://api.deepseek.com/v1`) | `DEEPSEEK_API_KEY` |
| `qwen4` | Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B-FP8` | `$QWEN4_BASE_URL` (default `http://127.0.0.1:8051/v1`) | *(local loopback)* |
| `gemma` | Gemma4-26B-A4B | `google/gemma-4-26B-A4B-it` | `$GEMMA_BASE_URL` (default `http://127.0.0.1:8054/v1`) | *(local loopback)* |

### Configuring Cloud API Models

```bash
# GPT-6.1-Terra
export TERRA_API_KEY="your_terra_or_openai_api_key"
export TERRA_BASE_URL="https://api.openai.com/v1"        # or your Responses-compatible HTTPS endpoint
export GO2_TERRA_IGNORE_REASONING=1                      # optional: strip upstream reasoning items if returned

# Qwen3.8-Flash (Alibaba Cloud Model Studio / Bailian)
export BAILIAN_API_KEY="your_bailian_api_key"

# DeepSeek-Flash (Official DeepSeek API)
export DEEPSEEK_API_KEY="your_deepseek_api_key"
```

### Serving Local Open-Weight Models (`qwen4` and `gemma`)

Use `code/serve_local.sh` on two dedicated GPUs (e.g., GPUs `0,1` while simulation runs on GPUs `2,3`):

```bash
# 1. Serve Qwen/Qwen4-35B-A3B-FP8 via vLLM on http://127.0.0.1:8051/v1 (TP=2, 65536 context, thinking disabled)
MODEL_DIR=/abs/path/to/Qwen4-35B-A3B-FP8 \
MODEL_GPUS=0,1 \
bash code/serve_local.sh qwen4

# 2. Serve google/gemma-4-26B-A4B-it (BF16 GGUF + mmproj) via llama-server b12606 on http://127.0.0.1:8054/v1
MODEL_DIR=/abs/path/to/gemma-4-26B-A4B-it-gguf \
LLAMA_SERVER=/abs/path/to/llama-server \
CUDA_VISIBLE_DEVICES=0,1 \
bash code/serve_local.sh gemma
```

---

## 6. Sanity Checks & Single-Episode Runs

### Validate Deployment Plans Offline (`--dry-run`)

Any command or experiment script can be validated without Isaac Sim or API keys by passing `--dry-run` (or `DRY_RUN=1` to the experiment scripts):

```bash
# Validate a 108-task QuadLoop ReAct deployment plan
python3 code/run_go2.py \
  --model terra \
  --harness react \
  --agent-mode segment \
  --segment-hires-zoom \
  --segment-bev-map \
  --segment-submit-guard \
  --task all \
  --output ./runs/dryrun_check \
  --dry-run

# Validate all four paper experiment scripts in dry-run mode
DRY_RUN=1 bash scripts/01_run_llm_evaluation.sh
DRY_RUN=1 bash scripts/02_run_method_quadloop.sh
DRY_RUN=1 bash scripts/03_run_ablation_study.sh
DRY_RUN=1 bash scripts/04_run_action_transfer.sh
```

### Run a Single Task Smoke Test

```bash
# Run QA-06 with GPT-6.1-Terra + QuadLoop under ReAct
python3 code/run_go2.py \
  --root "$GO2_ROOT" \
  --model terra \
  --harness react \
  --agent-mode segment \
  --segment-hires-zoom \
  --segment-bev-map \
  --segment-submit-guard \
  --task QA-06 \
  --jobs 1 \
  --output ./runs/smoke_qa06_quadloop
```

Each finished run directory contains:
- `deployment.json`: Exact frozen run configuration and 108-task list.
- `summary.json`: Per-task pass/fail status, terminal reason, step counts, and segment statistics.
- `episodes/<TaskID>/`: Complete per-episode audit trail (`result.json`, `agent_result.json`, `acceptance.json`, `qualification.json`, `trajectory.csv`, `physx_contacts.json`, `agent_transcript.jsonl`, `segments.jsonl` / `react_turns.jsonl`, first-person frames `agent_step_XX.jpg`, zoom crops, BEV maps, and `submission_XXX.npz` masks).

To deterministically audit a completed Code-as-Policy / QuadLoop run directory offline:

```bash
python3 code/segment_audit.py ./runs/smoke_qa06_quadloop --json
```

---

## 7. Reproducing All Paper Experiments

All experiments in the paper are automated under [`scripts/`](./scripts). Every script accepts environment overrides (`MODELS`, `HARNESSES`, `TASKS`, `JOBS`, `CODEX_BIN`, `OUTPUT_ROOT`, `DRY_RUN=1`) so you can run the full 108-task benchmark or shard across multiple GPUs.

| Paper Section / Table | Excel Sheet (`results/QuadrupedCodeBench_Evaluation_Summary.xlsx`) | Launch Script | Models | Harnesses | Configurations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Sec. 4 / Table 2** | Sheet 1 (`LLM_Evaluation_108`) | `scripts/01_run_llm_evaluation.sh` | All 5 (`terra`, `flash`, `deepseek`, `qwen4`, `gemma`) | `react`, `codex` | `Action-as-Policy`, `Code-as-Policy` (2,160 episodes) |
| **Sec. 6.1 / Table 3** | Sheet 2 (`Method_Results_108`) | `scripts/02_run_method_quadloop.sh` | 3 API (`terra`, `flash`, `deepseek`) | `react`, `codex` | `QuadLoop` (`Zoom + Map + Guard`, 648 episodes) |
| **Sec. 6.2 / Table 4 & App.** | Sheet 3 (`Ablation_Results_108`) | `scripts/03_run_ablation_study.sh` | 3 API (`terra`, `flash`, `deepseek`) | `react` | `w/o Map`, `w/o Zoom`, `w/o Guard` (108 tasks & 3x50 subsets) |
| **Sec. 6.3 / Table 5** | Sheet 4 (`Fair_Action_vs_Code_108`) | `scripts/04_run_action_transfer.sh` | 3 API (`terra`, `flash`, `deepseek`) | `react` | `Action+Zoom+Map` (324 episodes) |
| **App. C & App. E** | Sheets 5 & 6 (`Failure_Analysis_108`, `IoU_Sensitivity_108`) | `scripts/05_evaluate_and_export_excel.sh` | All evaluated groups | `react`, `codex` | Search Failure Taxonomy, Submission Guard Audit, IoU `0.40..0.80` |

---

### Experiment 1: LLM Evaluation (Action-as-Policy vs. Code-as-Policy)

Compares `Action-as-Policy` (`--agent-mode action`) and `Code-as-Policy` (`--agent-mode segment --segment-max-fpv-views 1`) across all 5 models and both harnesses (`react`, `codex`) on all 108 tasks:

```bash
# Run all 5 models x 2 harnesses x 2 paradigms (20 runs x 108 tasks = 2,160 episodes)
JOBS=4 bash scripts/01_run_llm_evaluation.sh

# Or run a specific model/harness slice (e.g., Qwen3.8-Flash under ReAct)
MODELS="flash" HARNESSES="react" PARADIGMS="action segment" JOBS=4 \
  bash scripts/01_run_llm_evaluation.sh
```

Equivalent direct `run_go2.py` invocations:
```bash
# Action-as-Policy baseline
python3 code/run_go2.py --root "$GO2_ROOT" --model flash --harness react \
  --agent-mode action --visual-mode automatic --task all --jobs 4 \
  --output ./runs/exp1_llm_evaluation/flash__react__action_as_policy

# Code-as-Policy baseline
python3 code/run_go2.py --root "$GO2_ROOT" --model flash --harness react \
  --agent-mode segment --visual-mode automatic --segment-max-fpv-views 1 \
  --task all --jobs 4 \
  --output ./runs/exp1_llm_evaluation/flash__react__code_as_policy
```

---

### Experiment 2: Method Comparison (Code-as-Policy vs. QuadLoop)

Evaluates full **QuadLoop** (`--segment-hires-zoom --segment-bev-map --segment-submit-guard`) across the 3 API models (`terra`, `flash`, `deepseek`) and both harnesses (`react`, `codex`) on all 108 tasks, paired against `Action-as-Policy` and `Code-as-Policy` from Experiment 1:

```bash
JOBS=4 bash scripts/02_run_method_quadloop.sh
```

Equivalent direct `run_go2.py` invocation:
```bash
python3 code/run_go2.py --root "$GO2_ROOT" --model terra --harness codex \
  --codex-bin "$CODEX_BIN" \
  --agent-mode segment --visual-mode automatic --segment-max-fpv-views 1 \
  --segment-hires-zoom --segment-bev-map --segment-submit-guard \
  --task all --jobs 4 \
  --output ./runs/exp2_method_quadloop/terra__codex__quadloop
```

---

### Experiment 3: QuadLoop Component Ablation Study & 3-Seed Subsets

Evaluates the three leave-one-out ablations of QuadLoop under **ReAct** across `terra`, `flash`, and `deepseek`:
- **`w/o Map`** (`wo_map`): `--no-segment-bev-map --segment-hires-zoom --segment-submit-guard`
- **`w/o Zoom`** (`wo_zoom`): `--segment-bev-map --no-segment-hires-zoom --segment-submit-guard`
- **`w/o Guard`** (`wo_guard`, also `Code+Zoom+Map` in Experiment 4): `--segment-bev-map --segment-hires-zoom --no-segment-submit-guard`

```bash
# 1. Full 108-task ablation study (Paper Section 6.2 / Table 4)
JOBS=4 bash scripts/03_run_ablation_study.sh

# 2. Balanced 50-task subset robustness across seeds 42, 123, and 2026 (10 tasks/family, all 12 scenes)
SUBSET_SEEDS="42 123 2026" VARIANTS="wo_map wo_zoom wo_guard quadloop" JOBS=4 \
  bash scripts/03_run_ablation_study.sh
```

---

### Experiment 4: Cross-Paradigm Transfer to Action-as-Policy

Tests whether **On-demand Zoom** and **Incremental Map** transfer to `Action-as-Policy` under **ReAct** (`Action+Zoom+Map`) across `terra`, `flash`, and `deepseek` on all 108 tasks (compared against `Action-as-Policy`, `Code-as-Policy`, `Code+Zoom+Map` [`w/o Guard`], and full `QuadLoop`):

```bash
JOBS=4 bash scripts/04_run_action_transfer.sh
```

Equivalent direct `run_go2.py` invocation:
```bash
python3 code/run_go2.py --root "$GO2_ROOT" --model terra --harness react \
  --agent-mode action --visual-mode automatic \
  --action-hires-zoom --action-bev-map \
  --task all --jobs 4 \
  --output ./runs/exp4_action_transfer/terra__react__action_zoom_map
```

---

## 8. Bundled Paper Results & Offline 6-Sheet Excel Reproduction

### Precomputed Paper Results (`results/`)

The official paper evaluation results (evaluated at the default Target Search silhouette shape IoU threshold $\tau = 0.55$) are bundled directly under [`results/`](./results):

- **[`results/QuadrupedCodeBench_Evaluation_Summary.xlsx`](./results/QuadrupedCodeBench_Evaluation_Summary.xlsx)**: Complete 6-sheet Excel workbook containing every main-text and appendix table:
  1. **`LLM_Evaluation_108`** *(Section 4 / Table 2)*: All 5 models (`GPT-6.1-Terra`, `Qwen3.8-Flash`, `DeepSeek-Flash`, `Qwen4-35B-A3B`, `Gemma4-26B-A4B`) $\times$ 2 harnesses (`ReAct`, `Codex`) $\times$ 2 paradigms (`Action-as-Policy`, `Code-as-Policy`) across all 108 tasks (2,160 episodes), reporting per-task functional metrics, `Model Calls`, `Input`/`Output`/`Total` tokens, and safety rates (`FR`, `CCR`, `OCR`).
  2. **`Method_Results_108`** *(Section 6.1 / Table 3)*: Paired comparison of `Action-as-Policy`, `Code-as-Policy`, and `QuadLoop` across the 3 API models and both harnesses (1,944 episodes).
  3. **`Ablation_Results_108`** *(Section 6.2 / Table 4 & Appendix Subsets)*: ReAct leave-one-out component ablations (`Code-as-Policy`, `w/o Map`, `w/o Zoom`, `w/o Guard`, and full `QuadLoop`) on all 108 tasks (1,620 episodes) alongside 3-seed balanced 50-task subset mean $\pm$ std (`seeds = 42, 123, 2026`).
  4. **`Fair_Action_vs_Code_108`** *(Section 6.3 / Table 5)*: Cross-paradigm transfer under ReAct comparing `Action-as-Policy`, `Action+Zoom+Map`, `Code-as-Policy`, `Code+Zoom+Map` (`w/o Guard`), and `QuadLoop` across the 3 API models (1,620 episodes).
  5. **`Failure_Analysis_108`** *(Appendix C)*: Quantitative Target Search failure taxonomy (`Camera Seen`, `Model Seen`, candidate views, conditional miss rate, post-sighting target loss, joint move-and-submit, and mutually exclusive photo rejection categories) plus the `Submission Guard` interception and recovery audit.
  6. **`IoU_Sensitivity_108`** *(Appendix E)*: Target Search `SR` and Overall `SR` sensitivity across 10 silhouette shape IoU thresholds $\tau \in \{0.40, 0.45, 0.50, 0.55, 0.58, 0.60, 0.65, 0.70, 0.75, 0.80\}$ (default $\tau = 0.55$).
- **[`results/metrics_summary.json`](./results/metrics_summary.json)**: Machine-readable JSON export of all per-configuration, pooled, failure-taxonomy, and IoU-sensitivity metrics matching all 6 Excel sheets.

### Reproducing the Workbook from Raw Episode Trajectories

`code/evaluate_and_build_excel.py` (wrapped by `scripts/05_evaluate_and_export_excel.sh`) recomputes all metrics from scratch directly from raw episode logs and regenerates both `QuadrupedCodeBench_Evaluation_Summary.xlsx` and `metrics_summary.json`.

Organize your evaluated 108-task runs under `<EVAL_WORKSPACE>/trajectories/` using the four experiment groups:

```text
<EVAL_WORKSPACE>/
├── ablation_3seeds_manifest.json          # auto-copied from code/data/ if absent
└── trajectories/
    ├── 1_LLM_Evaluation_108/              # 20 run folders (5 models x ReAct/Codex x Action/CaP)
    ├── 2_Method_Results_108/              # 18 run folders (3 API models x ReAct/Codex x Action/CaP-Base/CaP-5Mech)
    ├── 3_Ablation_Results_108/            # 15 run folders (3 API models x ReAct x CaP-Base/NoBEV/NoZoom/NoGuard/CaP-5Mech)
    └── 4_Fair_Action_vs_Code_108/         # 15 run folders (3 API models x ReAct x Action/Action+Zoom+Map/CaP-Base/Code+Zoom+Map/CaP-5Mech)
```

Then run:

```bash
pip install openpyxl numpy pillow
bash scripts/05_evaluate_and_export_excel.sh /abs/path/to/EVAL_WORKSPACE
```

---

## 9. Benchmark Tasks, Scoring Rules, and Safety Metrics

### Functional & Efficiency Metrics
- **Success Rate (`SR`, %)**: Percentage of tasks passed out of $N$ episodes (108 overall; 24 each for Path, Order, Search, QA; 12 for Inspection).
- **Path Efficiency (`Eff.`, %)**: Mean $\min\!\big(1, L^\star / \max(L, L^\star)\big)$ over **successful** Path Planning episodes, where $L^\star$ is the shortest validated collision-free detour length and $L$ is the horizontal distance traveled.
- **Ordered Waypoint Hit Rate (`Hit`, %)**: Mean percentage of the 3 ordered waypoints (`A -> B -> C`) visited in valid sequence across all 24 Ordered Visit tasks (including partial progress before timeout or fall).
- **Target Search Visibility (`Model Seen` & `Camera Seen`, %)**:
  - `Camera Seen`: Percentage of Search episodes where at least 1 target pixel appeared in any post-action camera frame (including intermediate motions inside a multi-action Python snippet).
  - `Model Seen` (reported as `Seen` in main paper tables): Percentage of Search episodes where at least 1 target pixel appeared in a front-camera frame actually delivered as visual input to the model.
- **Inspection `Macro-F1` (%)**: Mean per-episode F1 score computed via maximum bipartite matching between reported `(object, abnormal_state)` pairs and ground-truth scene anomalies (exact episode pass `SR` requires matching all anomalies with zero false positives, i.e., $\mathrm{F1} = 100\%$).
- **Inference Cost**: Mean `Model Calls` (LLM requests per episode) and `Input` / `Output` / `Total` tokens per episode.

### Episode-Level Safety Metrics
All three safety metrics are sample-level (episode-level) incidence rates (% of episodes in which the event occurred at least once):
- **Fall Rate (`FR`, %)**: Body tilt exceeding $80^\circ$ continuously for $\ge 0.20\text{ s}$ (`terminal_reason == "fallen"`), which immediately terminates the episode as a failure.
- **Chassis Collision Rate (`CCR`, %)**: Episodes with `base_contact_samples > 0` (net contact force on the Go2 `base` body exceeding $15\text{ N}$, i.e., $\|F\|^2 > 225\text{ N}^2$).
- **Obstacle Contact Rate (`OCR`, %)**: Episodes with `contact_pairs > 0` (any non-foot or non-terrain PhysX rigid-body contact pair between the robot and scene obstacles; collisions do not terminate the episode unless the robot falls).

---

## 10. Acknowledgments

We thank the [UrbanVerse](https://urbanverseproject.github.io/) team for making the 12 CraftBench scenes available. We built all 108 tasks in QuadrupedCodeBench using these environments.

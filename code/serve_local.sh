#!/usr/bin/env bash
# Standalone service for an existing local model directory. No credentials required.
set -euo pipefail
: "${MODEL_DIR:?Set MODEL_DIR to a local model directory}"
weights=$(cd "$MODEL_DIR" && pwd -P)
case "${1:-}" in
qwen4)
    : "${MODEL_GPUS:?Select two allocated host GPU IDs, e.g. 0,1}"
    [[ "$MODEL_GPUS" =~ ^[0-9]+,[0-9]+$ ]] || { echo "Expected n,m" >&2; exit 2; }
    [[ "${MODEL_GPUS%,*}" != "${MODEL_GPUS#*,}" ]] || { echo "Select two distinct GPUs" >&2; exit 2; }
    test -s "$weights/config.json"
    image=vllm/vllm-openai@sha256:201cdf355f51b9d38c41d5ea88d0b49c5dca94dc96781fa03376fce4dfe3b336
    exec docker run --rm --gpus '"device='"$MODEL_GPUS"'"' --ipc=host \
      --mount type=bind,src="$weights",dst=/model,readonly \
  -p 127.0.0.1:8051:8048 \
  -e HF_HUB_OFFLINE=1 -e VLLM_ENABLE_CUDA_COMPATIBILITY=1 -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e VLLM_USE_RUST_FRONTEND=0 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  -e NCCL_P2P_DISABLE=1 -e NCCL_DEBUG=INFO \
  --entrypoint /bin/bash "$image" -c '
  set -euo pipefail
  nvidia-smi -L
  export LD_LIBRARY_PATH=/usr/local/cuda/compat:${LD_LIBRARY_PATH:-}
  python3 -c "import torch,vllm; print(torch.__version__,vllm.__version__); print(torch.cuda.device_count()); print(torch.cuda.get_device_capability()); torch.ones(1,device=\"cuda\").item(); print(\"CUDA ready\")"
  exec vllm serve /model --served-model-name Qwen/Qwen4-35B-A3B-FP8 \
    --host 0.0.0.0 --port 8048 --trust-remote-code --tensor-parallel-size 2 \
    --max-model-len 65536 --max-num-seqs 8 --gpu-memory-utilization 0.90 \
    --kv-cache-dtype bfloat16 --attention-config.indexer_kv_dtype bf16 \
    --engram-config "{\"cpu_offload\":false}" \
    --skip-mm-profiling --limit-mm-per-prompt "{\"image\":160,\"video\":0}" \
    --enforce-eager --disable-flashinfer-autotune --disable-custom-all-reduce \
    --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
    --default-chat-template-kwargs "{\"enable_thinking\":false}"
  '

    ;;
gemma)
    : "${LLAMA_SERVER:?Set LLAMA_SERVER to the path of llama-server b12606 with CUDA}"
    : "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to the allocated GPUs}"
    server="$LLAMA_SERVER"
model="$weights/gemma-4-26B-A4B-it-BF16.gguf"
vision="$weights/mmproj-gemma-4-26B-A4B-it-BF16.gguf"
template="$weights/chat_template.jinja"
alias_name='google/gemma-4-26B-A4B-it'

test -x "$server"
test "$(stat -c %s "$model")" = 50505137152
test "$(stat -c %s "$vision")" = 1194828160
printf '%s  %s\n' 'ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4' "$template" |
    sha256sum --check --quiet -

IFS=, read -r -a allocated <<< "$CUDA_VISIBLE_DEVICES"
case ${#allocated[@]} in
    2) devices=CUDA0,CUDA1             split=1,1     ubatch=1024 ;;
    3) devices=CUDA0,CUDA1,CUDA2       split=1,1,1   ubatch=1536 ;;
    4) devices=CUDA0,CUDA1,CUDA2,CUDA3 split=1,1,1,1 ubatch=1536 ;;
    *) echo "Expected 2, 3 or 4 GPUs." >&2; exit 1 ;;
esac
# The 24 GiB 3090 also holds the vision tower on CUDA0. Keep the same
# images, 8 slots and context limits, but encode fewer tokens at a time.
batch=2048
image_batch=1024
if nvidia-smi --query-gpu=name --format=csv,noheader | grep -q 'RTX 3090'; then
    ubatch=256
    batch=1024
    image_batch=256
fi
# With unified KV, ctx-size is the pool, not the budget for an individual trial.
# Disable auto-fit so a memory shortage cannot silently shrink the context.
# The eight ongoing episodes reuse long, image-heavy prefixes. Keep idle KV
# slots resident between calls and limit the number of snapshots per slot.
slots=8
tokens_per_slot=65536
exec "$server" --host 127.0.0.1 --port 8054 --no-webui --no-slots \
    --model "$model" --mmproj "$vision" --alias "$alias_name" \
    --device "$devices" --mmproj-device CUDA0 --n-gpu-layers 99 \
    --split-mode layer --tensor-split "$split" --fit off --flash-attn on \
    --parallel "$slots" --ctx-size "$((slots * tokens_per_slot))" \
    --kv-unified --kv-unified-per-slot "$tokens_per_slot" --no-context-shift \
    --no-cache-idle-slots --ctx-checkpoints 4 \
    --batch-size "$batch" --ubatch-size "$ubatch" --mtmd-batch-max-tokens "$image_batch" \
    --threads "${MODEL_THREADS:-16}" \
    --jinja --chat-template-file "$template" --reasoning off --reasoning-budget 0 \
    --timeout 300 --log-verbosity 4

    ;;
*) echo "Usage: bash serve_local.sh qwen4|gemma" >&2; exit 2 ;;
esac

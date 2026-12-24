#!/bin/bash
# Start the released model with vLLM. Usage: run/server.sh [default|thinking_off] [port]
# default      = no option about thinking is passed, so the model's own chat template decides (it thinks)
# thinking_off = the same server, the same model, with enable_thinking=false
set -e
MODEL=${MODEL:-VillanovaAI/Villanova2-15B-A3B}
NAME=${NAME:-Villanova2-15B-A3B}
MODE=${1:-default}
PORT=${2:-8000}
EXTRA=()
[ "$MODE" = thinking_off ] && EXTRA=(--default-chat-template-kwargs '{"enable_thinking": false}')
exec vllm serve "$MODEL" --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
  --max-model-len 40960 --gpu-memory-utilization 0.85 ${VLLM_ARGS:---moe-backend triton} "${EXTRA[@]}"

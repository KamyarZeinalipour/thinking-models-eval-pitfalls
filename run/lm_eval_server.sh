#!/bin/bash
# lm-evaluation-harness 0.4.13 against a server started by run/server.sh (chat API).
# Use it to see the empty answers when the reasoning is never closed:
#   VLLM_ARGS="--moe-backend triton --reasoning-parser qwen3" run/server.sh default 8000
#   python tools/recorder.py proxy 8001 8000 out/gsm8k.jsonl &        (saves every request and answer)
#   run/lm_eval_server.sh 8001 out/with_examples
#   run/lm_eval_server.sh 8001 out/no_examples --num_fewshot 0
set -e
NAME=${NAME:-Villanova2-15B-A3B}
TASKS=${TASKS:-gsm8k,minerva_math500}
PORT=${1:-8000}
OUT=${2:-out/lm_eval_server}
shift 2 2>/dev/null || shift $#
lm_eval --model local-chat-completions --tasks "$TASKS" --apply_chat_template --log_samples --output_path "$OUT" \
  --model_args "model=$NAME,base_url=http://127.0.0.1:$PORT/v1/chat/completions,num_concurrent=256,max_retries=3,timeout=1800,max_length=40960,max_gen_toks=16384" "$@"

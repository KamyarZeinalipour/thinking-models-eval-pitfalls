#!/bin/bash
# lm-evaluation-harness 0.4.13 with the vLLM backend.
#   run/lm_eval.sh default_limit   thinking on, reasoning removed, the backend's default limit (256 tokens)
#   run/lm_eval.sh enough_tokens   the same command, only max_gen_toks=16384 is added
set -e
MODEL=${MODEL:-VillanovaAI/Villanova2-15B-A3B}
MODE=${1:-enough_tokens}
TASKS=${TASKS:-gsm8k,minerva_math500,mgsm_native_cot_en,mgsm_native_cot_de,mgsm_native_cot_es,mgsm_native_cot_fr,ifeval}
ARGS="pretrained=$MODEL,dtype=auto,gpu_memory_utilization=0.85,max_model_len=40960"
[ "$MODE" = enough_tokens ] && ARGS="$ARGS,max_gen_toks=16384"
ARGS="$ARGS,enable_thinking=True,think_end_token=</think>"
python tools/lm_eval_new_vllm.py --model vllm --model_args "$ARGS" --tasks "$TASKS" \
  --apply_chat_template --batch_size auto --log_samples --output_path "out/lm_eval_$MODE"

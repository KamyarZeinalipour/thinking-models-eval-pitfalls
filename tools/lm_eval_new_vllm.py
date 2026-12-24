"""Start lm-evaluation-harness 0.4.13 with a newer vLLM (0.27.1). Nothing in the tasks, prompts or scoring is changed.

Three small differences between the two versions are handled here:
- a vLLM helper function was renamed
- the old `swap_space` option no longer exists
- `moe_backend=triton` is needed by some mixture-of-experts models on some GPUs
"""
import vllm
import vllm.entrypoints.chat_utils as chat_utils
from vllm.renderers.hf import resolve_chat_template

chat_utils.resolve_hf_chat_template = resolve_chat_template
_init = vllm.LLM.__init__


def init(self, *args, **kwargs):
    kwargs.pop('swap_space', None)
    kwargs.setdefault('moe_backend', 'triton')
    _init(self, *args, **kwargs)


vllm.LLM.__init__ = init

if __name__ == '__main__':
    from lm_eval.__main__ import cli_evaluate
    cli_evaluate()

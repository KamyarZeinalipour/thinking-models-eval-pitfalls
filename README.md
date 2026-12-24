# Thinking models: evaluation pitfalls

Many recent models write their reasoning first and the answer after it. Common evaluation tools were built for models that answer directly, and some of their default settings cut the text before the answer appears. The tool gives no error. It reports a very low score, and the score looks like a weak model.

This repository shows the problem on a public model, with the commands and the results ([results/scores.csv](results/scores.csv)), and gives a short checklist to avoid it.

**This is not an evaluation framework.** It only contains the checks I ran with public tools (EuroEval, lm-evaluation-harness, and the GPQA prompt and scoring from OpenAI's simple-evals).

I am part of the Villanova team. All checks use public models and public tools, so anyone can repeat them.

## The problem in one example

EuroEval 18.0.0 allows 32 generated tokens for reading comprehension. Below, Villanova2-15B-A3B answers the same SQuAD requests three times. The model, the prompts and the server are the same. Only the setting in the first column changes.

| Setting | Exact match | F1 | Answers cut by the limit |
|---|---:|---:|---:|
| Server default (the model thinks), 32 tokens | 0.00 | 4.43 | all |
| Thinking off, 32 tokens | 61.27 | 80.33 | none |
| Thinking on, 8192 tokens, reasoning not removed | – | 5.84 | – |

The first row does not measure reading comprehension. It compares the first 32 tokens of the reasoning with the gold answer. The last row shows that more tokens alone are not enough: the reasoning also has to be removed before scoring.

These numbers come from 12,983 recorded requests, 12,869 of them matched to a gold answer, scored with the standard SQuAD normalisation. EuroEval itself reports the same: F1 4.41 and 4.45 with the server default (two separate runs), and **F1 80.31, exact match 61.20** with thinking off.

The same happens in other languages. EuroEval, reading comprehension, F1:

| Dataset | Server default | Thinking off |
|---|---:|---:|
| English (SQuAD) | 4.38 | 80.28 |
| French (FQuAD) | 1.50 | 63.95 |
| German (GermanQuAD) | 2.95 | 51.22 |
| Italian (SQuAD-it) | 1.84 | 69.61 |
| Portuguese (MultiWikiQA-pt) | 3.76 | 67.90 |
| Spanish (MLQA-es) | 1.58 | 60.28 |
| **Mean** | **2.67** | **65.54** |

Portuguese is not one of the languages listed for this model. Without it, the means are 2.45 and 65.07.

## Checklist

Before you publish a score for a thinking model, check these six points.

1. **Does the model think by default?** Look at the chat template with `enable_thinking` not set. Models differ: some think, some do not. If you compare models with "default settings", you may compare one model that thinks with another that does not.
2. **Is the token limit long enough for the reasoning and the answer?** Print the limit that is really used for each task, not the one you expect.
3. **How many answers were cut?** Count `finish_reason == "length"`. If many answers were cut, the score is not valid.
4. **Is the reasoning closed, and is it removed before scoring?** Count the answers without `</think>` and the empty answers. Check that the text given to the scorer starts after `</think>`.
5. **Does the answer pattern fit what the model writes?** Count how many answers have no extracted value. A correct answer in another format is scored as wrong.
6. **Do the scores agree with each other?** The 250 English MGSM questions come from the GSM8K test set, so a model should not be very good at one and fail the other. A score below random guessing on a multiple-choice task also points to the setup.

Always save the raw answers. Ten of them are often enough to see the problem.

## Where this happens in the tools

**EuroEval 18.0.0**

- The limits are 32 tokens for [reading comprehension](https://github.com/EuroEval/EuroEval/blob/v18.0.0/src/euroeval/tasks.py#L104), 128 for [named entity recognition](https://github.com/EuroEval/EuroEval/blob/v18.0.0/src/euroeval/tasks.py#L70) and 256 for [summarization](https://github.com/EuroEval/EuroEval/blob/v18.0.0/src/euroeval/tasks.py#L201).
- With a model on your own server (`--api-base`), I found no EuroEval option that turns thinking off. It has to be set on the server, for example with `--default-chat-template-kwargs '{"enable_thinking": false}'` in vLLM.
- The returned text is [scored as it is](https://github.com/EuroEval/EuroEval/blob/v18.0.0/src/euroeval/benchmark_modules/litellm.py#L487). A cut answer gives no warning.
- Summarization can fail in the same way. On French (OrangeSum), chrF3++ is 1.03 with the server default and 35.93 with thinking off. On English (CNN/DailyMail) the difference is small: 36.38 and 38.20.
- Not every task is affected in the same way. For English named entity recognition (CoNLL), where EuroEval asks the server for a fixed JSON format, I got a micro-F1 of 45.76 with the default and 47.96 with thinking off.

**lm-evaluation-harness 0.4.13**

- The vLLM backend generates [256 tokens by default](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/models/vllm_causallms.py#L76), unless the task or the user sets another limit.
- If the model never writes `</think>`, there is nothing to remove: the vLLM backend scores the whole text, reasoning included. Through a server with a reasoning parser, the same output becomes an empty answer.
- The documentation says that `think_end_token` [is required with `enable_thinking=True`](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/docs/interface.md).
- Open issues on the same subject: [#3382](https://github.com/EleutherAI/lm-evaluation-harness/issues/3382) (cut reasoning is scored as the answer), [#4397](https://github.com/EleutherAI/lm-evaluation-harness/issues/4397) (`enable_thinking` given in `chat_template_args` is overwritten), [#3404](https://github.com/EleutherAI/lm-evaluation-harness/issues/3404) and [#4720](https://github.com/EleutherAI/lm-evaluation-harness/issues/4720) (GPQA answer pattern).

## The same problem on other benchmarks

lm-evaluation-harness 0.4.13, Villanova2-15B-A3B, thinking on, `think_end_token=</think>`. The first two columns differ only in the token limit. The last one was run through the API backend with thinking turned off on the server. In GSM8K and MATH-500 the model often does not close its reasoning, and then the whole text is scored (see the next section).

| Benchmark | Thinking on, 256 tokens (default) | Thinking on, 16,384 tokens | Thinking off, 16,384 tokens |
|---|---:|---:|---:|
| MATH-500 (math_verify) | 18.4 | 78.8 | 74.4 |
| GSM8K (last number in the answer) | 72.18 | 92.27 | 89.76 |
| MGSM (mean of en, de, es, fr) | 27.5 | 89.1 | 88.3 |
| IFEval (instruction level, strict) | 87.29 | 87.29 | 89.21 |

With thinking on, IFEval does not change because the task sets its own limit of 1,280 tokens.

The prompt format matters too. With the 256-token limit, GSM8K moved between 27.22 and 79.76 for the same model when I changed only the number of examples, the way they are placed in the chat, the removal of the reasoning, or the use of the chat template. A score without the exact command is hard to interpret.

## When the reasoning is never closed

A reasoning parser on the server puts everything before `</think>` in a separate field. If the model never writes `</think>`, the answer field is empty and the question is scored as wrong, even when the right result is in the text.

Villanova2-15B-A3B does this in few-shot chat prompts. On GSM8K with five examples, thinking on, 16,384 tokens and `--reasoning-parser qwen3`:

| GSM8K, 1,319 questions | |
|---|---:|
| Score with five examples | 17.97 |
| Empty answers | 1,050 |
| Empty answers where the last number in the reasoning field is the right result | 977 |

This comes from three settings together: few-shot examples in chat format, thinking on, and a reasoning parser on the server. The examples show direct answers without reasoning, and the model seems to follow their format: it solves the problem directly, without writing a closing `</think>`. The parser then treats the whole text as reasoning. Changing any one of the three settings solves most of it: 84.99 without the examples (108 empty answers), 89.76 with thinking off (no empty answers), and 92.27 without the parser.

Other models can also give empty answers in this setup, for another reason. Qwen3.5-9B gets 63.46, with 458 empty answers. In 442 of them, the stop word "Question:" of the task appeared inside the reasoning and ended the answer too early.

So count the empty answers and look at the reasoning field before you read the score.

## What to publish with a score

1. The tool, its version and the full command.
2. Thinking on or off, and how it was set.
3. The token limit that was really used for each task.
4. The number of answers cut by the limit, and the number with no extracted answer.
5. The raw answers, when the licence of the dataset allows it.

## Samples of the raw answers

Two random samples (Python `random.Random(0)`), so you can see the problem yourself:

- [samples/squad_200.jsonl](samples/squad_200.jsonl): 200 SQuAD questions with the gold answers, the answer of the default run (all 200 are cut) and the answer with thinking off (none is cut).
- [samples/gsm8k_200.jsonl](samples/gsm8k_200.jsonl): 200 GSM8K questions from the run with five examples and a reasoning parser, with the answer field and the reasoning field. In 167 of them the answer field is empty.

## Repeat the checks

Versions: vLLM 0.27.1, transformers 5.18.0, torch 2.13.0, EuroEval 18.0.0, lm-evaluation-harness 0.4.13. EuroEval was installed in a separate environment and used only as a client.

```bash
# 1. SQuAD with EuroEval: record the default run, then change one setting at a time
run/server.sh default 8000                      # in one terminal
run/euroeval_recorded.sh 8000 out/squad         # in another terminal

# 2. EuroEval's own score with thinking off
run/server.sh thinking_off 8000
run/euroeval.sh squad 8000

# 3. GSM8K, MATH-500, MGSM and IFEval, before and after the longer limit
run/lm_eval.sh default_limit
run/lm_eval.sh enough_tokens

# 4. The empty answers when the reasoning is never closed
VLLM_ARGS="--moe-backend triton --reasoning-parser qwen3" run/server.sh default 8000
run/lm_eval_server.sh 8000 out/with_examples
run/lm_eval_server.sh 8000 out/no_examples --num_fewshot 0

# 5. GPQA with the prompt and scoring of OpenAI simple-evals (you need access to the dataset)
python tools/gpqa.py 8000 out/gpqa Villanova2-15B-A3B
```

To test another model, set `MODEL`, `NAME` and, if needed, `VLLM_ARGS`.

GPQA questions and answers are not included, because the authors of the dataset ask not to publish examples.

## Corrections

If something here is wrong, please open an issue with the command and the output. I will check it and correct it.

## Licence

The code is under the [MIT License](LICENSE). `tools/gpqa.py` uses the prompt and the answer pattern of [simple-evals](https://github.com/openai/simple-evals) (MIT License, Copyright (c) 2024 OpenAI).

The samples contain dataset questions and gold answers: [SQuAD](https://huggingface.co/datasets/rajpurkar/squad) (CC BY-SA 4.0, so `samples/squad_200.jsonl` is under the same licence) and [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (MIT License).

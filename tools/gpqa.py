"""GPQA with the prompt, answer pattern, shuffling and 4 repeats of OpenAI simple-evals
(github.com/openai/simple-evals, commit 652c89d, gpqa_eval.py and common.py, MIT License, Copyright (c) 2024 OpenAI).
usage: gpqa.py PORT OUTDIR MODEL_NAME"""
import json, os, random, re, sys, urllib.request, collections
from concurrent.futures import ThreadPoolExecutor
from datasets import load_dataset

PORT, OUT, NAME = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
QUERY_TEMPLATE_MULTICHOICE = """
Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{Question}

A) {A}
B) {B}
C) {C}
D) {D}
""".strip()
ANSWER_PATTERN_MULTICHOICE = r"(?i)Answer[ \t]*:[ \t]*\$?([A-D])\$?"


def items(variant):
    ex = [dict(r) for r in load_dataset('Idavidrein/gpqa', f'gpqa_{variant}', split='train')] * 4
    rng = random.Random(0)
    out = []
    for r in ex:
        p = rng.sample(range(4), 4)
        c = [r['Correct Answer'], r['Incorrect Answer 1'], r['Incorrect Answer 2'], r['Incorrect Answer 3']]
        c = [c[i] for i in p]
        out.append((QUERY_TEMPLATE_MULTICHOICE.format(Question=r['Question'], A=c[0], B=c[1], C=c[2], D=c[3]),
                    'ABCD'[c.index(r['Correct Answer'])]))
    return out


def ask(q, limit, think):
    b = {'model': NAME, 'messages': [{'role': 'user', 'content': q}], 'temperature': 0, 'max_completion_tokens': limit}
    if think is not None:
        b['chat_template_kwargs'] = {'enable_thinking': think}
    r = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(r, timeout=6000) as h:
        c = json.load(h)['choices'][0]
    return c['message'].get('content') or '', c['finish_reason']


def score(t, g):
    m = re.search(ANSWER_PATTERN_MULTICHOICE, t)
    x = m.group(1) if m else None
    return x, float(x == g)


SETUPS = (('server default', 256, None), ('server default', 2048, None), ('server default', 16384, None),
          ('thinking off', 2048, False), ('thinking off', 16384, False))
for variant in ('diamond', 'main'):
    it = items(variant)
    for name, limit, think in SETUPS:
        with ThreadPoolExecutor(256) as ex:
            a = list(ex.map(lambda x: ask(x[0], limit, think), it))
        raw = [score(t, g) for (t, _), (_, g) in zip(a, it)]
        ans = [score(t.split('</think>')[-1], g) for (t, _), (_, g) in zip(a, it)]
        n = len(it)
        print('GPQA', variant, '|', name, '| limit', limit, '| n', n,
              '| score', round(100 * sum(s for _, s in ans) / n, 2),
              '| score, reasoning left in', round(100 * sum(s for _, s in raw) / n, 2),
              '| no letter found', sum(x is None for x, _ in ans),
              '| finish', dict(collections.Counter(f for _, f in a)),
              '| has_</think>', sum('</think>' in t for t, _ in a), flush=True)
        fn = f"{OUT}/{variant}_{name.replace(' ', '_')}_{limit}.jsonl"
        with open(fn, 'w') as h:
            for i, ((t, f), (x, s), (_, g)) in enumerate(zip(a, ans, it)):
                h.write(json.dumps({'i': i, 'gold': g, 'extracted': x, 'score': s, 'finish': f, 'answer': t}, ensure_ascii=False) + '\n')

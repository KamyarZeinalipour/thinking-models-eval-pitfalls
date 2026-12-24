"""Save what EuroEval sends and receives, then send the same requests again with one setting changed.

  python tools/recorder.py proxy  LISTEN_PORT SERVER_PORT OUT.jsonl   (forwards requests unchanged)
  python tools/recorder.py replay SERVER_PORT OUT.jsonl               (four setups, SQuAD EM and F1)

The replay uses the standard SQuAD v1.1 normalisation, exact match and F1. The gold answers are read
from the SQuAD validation and train sets on the Hugging Face Hub.
"""
import collections
import json
import re
import string
import sys
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# name -> what is changed in the recorded request; None = keep the recorded answer
SETUPS = {
    'recorded (server default, EuroEval limit)': None,
    'thinking off, same limit': {'chat_template_kwargs': {'enable_thinking': False}},
    'thinking on, same limit': {'chat_template_kwargs': {'enable_thinking': True}},
    'thinking on, 8192 tokens, reasoning removed': {'chat_template_kwargs': {'enable_thinking': True}, 'max_completion_tokens': 8192},
}


def post(port, path, body):
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=body, headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=1500) as h:
            return h.status, h.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def proxy(listen, server, out):
    lock = threading.Lock()
    fh = open(out, 'a')

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body):
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            with urllib.request.urlopen(f'http://127.0.0.1:{server}{self.path}') as h:
                self.reply(h.status, h.read())

        def do_POST(self):
            body = self.rfile.read(int(self.headers['Content-Length']))
            code, res = post(server, self.path, body)
            with lock:
                fh.write(json.dumps({'status': code, 'req': json.loads(body), 'res': json.loads(res)}) + '\n')
                fh.flush()
            self.reply(code, res)

        def log_message(self, *a):
            pass

    class Server(ThreadingHTTPServer):
        request_queue_size = 1024
        daemon_threads = True

    Server(('127.0.0.1', listen), Handler).serve_forever()


def norm(s):
    s = ''.join(c for c in s.lower() if c not in set(string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


def exact(p, g):
    return float(norm(p) == norm(g))


def f1(p, g):
    a, b = norm(p).split(), norm(g).split()
    same = sum((collections.Counter(a) & collections.Counter(b)).values())
    if not a or not b:
        return float(a == b)
    return 2 * same / (len(a) + len(b)) if same else 0.0


def gold_answers():
    from datasets import load_dataset
    gold = {}
    for split in ('train', 'validation'):
        for x in load_dataset('rajpurkar/squad', split=split):
            gold.setdefault(x['question'].strip(), []).append((x['context'].strip()[:80], x['answers']['text']))
    return gold


def replay(server, out):
    rows, seen = [], set()
    for line in open(out):
        d = json.loads(line)
        m = d['req'].get('messages')
        if d['status'] == 200 and m and len(m) >= 3 and json.dumps(m) not in seen:   # skip EuroEval's test calls
            seen.add(json.dumps(m))
            rows.append(d)
    print('unique SQuAD requests:', len(rows))
    print('settings sent by EuroEval:', {k: v for k, v in rows[0]['req'].items() if k != 'messages'})
    gold = gold_answers()
    golds = []
    for d in rows:
        user = d['req']['messages'][-1]['content']
        q = user.rsplit('Question:', 1)[-1].strip().split('\n')[0].strip()
        golds.append(next((t for c, t in gold.get(q, []) if c in user), None))
    print('matched to a gold answer:', sum(g is not None for g in golds))

    def ask(d, change):
        code, res = post(server, '/v1/chat/completions', json.dumps({**d['req'], **change}).encode())
        return json.loads(res)['choices'][0] if code == 200 else {'message': {'content': ''}, 'finish_reason': f'HTTP{code}'}

    saved = [{'question': d['req']['messages'][-1]['content'].rsplit('Question:', 1)[-1].strip().split('\n')[0], 'gold': g} for d, g in zip(rows, golds)]
    for name, change in SETUPS.items():
        if change is None:
            res = [d['res']['choices'][0] for d in rows]
        else:
            with ThreadPoolExecutor(256) as ex:
                res = list(ex.map(lambda d: ask(d, change), rows))
        text = [(c['message'].get('content') or '').strip() for c in res]
        if 'reasoning removed' in name:
            text = [t.split('</think>')[-1].strip() for t in text]
        ok = [(t, g) for t, g in zip(text, golds) if g]
        print(f'{name}: EM {100 * sum(max(exact(t, x) for x in g) for t, g in ok) / len(ok):.2f}'
              f'  F1 {100 * sum(max(f1(t, x) for x in g) for t, g in ok) / len(ok):.2f}'
              f'  finish reasons {dict(collections.Counter(c["finish_reason"] for c in res))}')
        for s, c in zip(saved, res):
            s[name] = {'answer': c['message'].get('content'), 'finish_reason': c['finish_reason']}
    with open(out.replace('.jsonl', '_setups.jsonl'), 'w') as h:
        for s in saved:
            h.write(json.dumps(s, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    if sys.argv[1] == 'proxy':
        proxy(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        replay(int(sys.argv[2]), sys.argv[3])

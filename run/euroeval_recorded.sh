#!/bin/bash
# The same EuroEval run, but every request and every answer is saved, because EuroEval deletes
# its answer cache when a benchmark is finished. The requests are forwarded unchanged.
# Then the same requests are sent again with one setting changed at a time.
# Usage: run/euroeval_recorded.sh [server port] [output folder]
set -e
PORT=${1:-8000}
OUT=${2:-out/squad}
PROXY_PORT=${PROXY_PORT:-8001}
mkdir -p "$OUT"
python tools/recorder.py proxy "$PROXY_PORT" "$PORT" "$OUT/squad.jsonl" &
P=$!
trap 'kill $P 2>/dev/null' EXIT
sleep 3
run/euroeval.sh squad "$PROXY_PORT"
python tools/recorder.py replay "$PORT" "$OUT/squad.jsonl"

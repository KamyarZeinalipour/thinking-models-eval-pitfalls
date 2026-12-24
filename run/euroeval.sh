#!/bin/bash
# EuroEval 18.0.0 against the server started by run/server.sh, with EuroEval's own defaults.
# Usage: run/euroeval.sh squad [port]
set -e
NAME=${NAME:-Villanova2-15B-A3B}
DATASET=${1:-squad}
PORT=${2:-8000}
euroeval --model "$NAME" --api-base "http://127.0.0.1:$PORT/v1" --api-key dummy \
  --dataset "$DATASET" --evaluate-test-split

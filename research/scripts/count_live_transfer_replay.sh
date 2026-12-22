#!/usr/bin/env bash
set -euo pipefail
raw=${1:?Supply original count workbooks and Harvard live archives}
out=${2:?Supply output directory}
mkdir -p "$out"
export PYTHONPATH="$PWD/src:$PWD/python-tools:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
run(){ "${RUNTIME_PYTHON:-.venv/bin/python}" -B scripts/run_python.py -B "$@"; }
bank=count_live_transfer_bank.json.gz
score=count_live_transfer_scores.json.gz
challenge=count_live_transfer_challenge.json.gz
external=count_live_transfer_external.json.gz
run scripts/count_live_transfer.py run "$raw" "$out/$bank" "$out/$score"
run scripts/count_live_transfer_challenge.py "$raw" "$out/$bank" "$out/$challenge"
run scripts/count_live_transfer_external.py "${3:-$raw}" "$out/$bank" "$out/$external" --harvard "$raw"
for name in "$bank" "$score" "$challenge" "$external"; do cmp "results/$name" "$out/$name"; done

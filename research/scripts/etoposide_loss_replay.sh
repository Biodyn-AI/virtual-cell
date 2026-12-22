#!/usr/bin/env bash
set -euo pipefail
raw=${1:?Supply Honeywell source directory}
out=${2:?Supply output directory}
mkdir -p "$out"
run(){ "${RUNTIME_PYTHON:-.venv/bin/python}" -B scripts/run_python.py -B scripts/etoposide_loss_transfer.py "$@"; }
frozen=etoposide_loss_frozen.json.gz
scores=etoposide_loss_scores.json.gz
run freeze "$raw" results/death_benchmark_counts.json.gz "$out/$frozen"
cmp "$out/$frozen" "results/$frozen"
run score "$raw" "$out/$frozen" "$out/$scores"
cmp "$out/$scores" "results/$scores"

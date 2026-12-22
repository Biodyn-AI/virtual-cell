#!/usr/bin/env bash
set -euo pipefail
raw=${1:?Supply the source directory}
out=${2:?Supply an output directory}
mkdir -p "$out"
run(){ "${RUNTIME_PYTHON:-.venv/bin/python}" -B scripts/run_python.py -B scripts/rb_rebound_challenge.py "$@"; }
run freeze "$raw" results "$out/rb_rebound_frozen.json.gz"
cmp "$out/rb_rebound_frozen.json.gz" results/rb_rebound_frozen.json.gz
run score "$raw" results "$out/rb_rebound_scores.json.gz" --frozen "$out/rb_rebound_frozen.json.gz"
cmp "$out/rb_rebound_scores.json.gz" results/rb_rebound_scores.json.gz

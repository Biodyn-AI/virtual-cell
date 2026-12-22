#!/usr/bin/env bash
set -euo pipefail
out=${1:?Supply an output directory}
mkdir -p "$out"
"${RUNTIME_PYTHON:-.venv/bin/python}" -B scripts/run_python.py -B scripts/rb_rna_network.py "$out/rb_rna_network.json.gz"
cmp "$out/rb_rna_network.json.gz" results/rb_rna_network.json.gz
"${RUNTIME_PYTHON:-.venv/bin/python}" -B scripts/run_python.py -B scripts/rb_rna_network_match.py "$out/rb_rna_network_match.json.gz"
cmp "$out/rb_rna_network_match.json.gz" results/rb_rna_network_match.json.gz

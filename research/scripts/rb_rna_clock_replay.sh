#!/usr/bin/env bash
set -euo pipefail
raw=${1:?Supply GEO source directory}
out=${2:?Supply replay output directory}
mkdir -p "$out"
run(){ "${RUNTIME_PYTHON:-.venv/bin/python}" -B scripts/run_python.py -B scripts/rb_rna_clock.py "$@"; }
run freeze "$raw" results "$out/rb_rna_clock_frozen.json.gz"
cmp "$out/rb_rna_clock_frozen.json.gz" results/rb_rna_clock_frozen.json.gz
run score "$raw" "$out/rb_rna_clock_frozen.json.gz" "$out/rb_rna_clock_scores.json.gz"
cmp "$out/rb_rna_clock_scores.json.gz" results/rb_rna_clock_scores.json.gz
lineage(){ "${RUNTIME_PYTHON:-.venv/bin/python}" -B scripts/run_python.py -B scripts/rb_rna_lineage.py "$@"; }
lineage freeze "$raw" results "$out/rb_rna_lineage_frozen.json.gz"
cmp "$out/rb_rna_lineage_frozen.json.gz" results/rb_rna_lineage_frozen.json.gz
lineage score "$raw" "$out/rb_rna_lineage_frozen.json.gz" "$out/rb_rna_lineage_scores.json.gz"
cmp "$out/rb_rna_lineage_scores.json.gz" results/rb_rna_lineage_scores.json.gz
day5(){ "${RUNTIME_PYTHON:-.venv/bin/python}" -B scripts/run_python.py -B scripts/rb_rna_day5.py "$@"; }
day5 freeze "$raw" results "$out/rb_rna_day5_frozen.json.gz"
cmp "$out/rb_rna_day5_frozen.json.gz" results/rb_rna_day5_frozen.json.gz
day5 score "$raw" "$out/rb_rna_day5_frozen.json.gz" "$out/rb_rna_day5_scores.json.gz"
cmp "$out/rb_rna_day5_scores.json.gz" results/rb_rna_day5_scores.json.gz

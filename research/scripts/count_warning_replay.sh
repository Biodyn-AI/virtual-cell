#!/usr/bin/env bash
set -euo pipefail
raw=${1:?Supply Vanderbilt count tables, the three Stanford workbooks, and Harvard LDS archives}
out=${2:?Supply a writable output directory}
mkdir -p "$out"
export PYTHONPATH="$PWD/src:$PWD/python-tools:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
run(){ "${RUNTIME_PYTHON:-.venv/bin/python}" -B scripts/run_python.py -B "$@"; }
scores=count_warning_scores.json.gz
bank=count_warning_frozen.json.gz
confirm=count_warning_confirmation.json.gz
controls=count_warning_controls.json.gz
replication=count_warning_replication.json.gz
sentinel=count_warning_sentinel.json.gz
run scripts/count_warning.py "$raw" "$out/$scores"
run scripts/count_warning_confirm.py freeze "$raw" "$out/$bank"
run scripts/count_warning_confirm.py score "$raw" "$out/$bank" "$out/$confirm"
run scripts/count_warning_controls.py "$raw" "$out/$scores" "$out/$confirm" "$out/$bank" "$out/$controls"
run scripts/count_warning_replication.py "$raw" "$out/$replication"
run scripts/count_warning_sentinel.py "$raw" "$out/$sentinel"
for f in "$scores" "$bank" "$confirm" "$controls" "$replication" "$sentinel"; do cmp "$out/$f" "results/$f"; done

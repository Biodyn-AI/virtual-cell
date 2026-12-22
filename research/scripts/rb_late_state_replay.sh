#!/usr/bin/env bash
set -euo pipefail
raw=${1:?Supply late-RB original-data directory}
out=${2:?Supply output directory}
mkdir -p "$out"
run(){ "${RUNTIME_PYTHON:-.venv/bin/python}" -B scripts/run_python.py -B "$@"; }
main=rb_late_state
run scripts/rb_late_state.py freeze "$raw" results "$out/${main}_frozen.json.gz"
run scripts/rb_late_state.py score "$raw" "$out/${main}_frozen.json.gz" "$out/${main}_scores.json.gz"
run scripts/rb_late_state_dundee.py "$out/${main}_scores.json.gz" "$out/${main}_frozen.json.gz" "$out/${main}_dundee_frozen.json.gz"
run scripts/rb_late_state_dundee_score.py "$raw" "$out/${main}_dundee_frozen.json.gz" "$out/${main}_dundee_scores.json.gz"
run scripts/rb_late_state_diagnose.py "$raw" "$out/${main}_frozen.json.gz" "$out/${main}_diagnosis.json.gz"
for name in frozen scores dundee_frozen dundee_scores diagnosis; do
    cmp "$out/${main}_${name}.json.gz" "results/${main}_${name}.json.gz"
done

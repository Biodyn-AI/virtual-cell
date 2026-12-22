#!/usr/bin/env bash
# Run from the project root with the six original source files on a mounted or staged volume.
set -euo pipefail
raw_dir=${1:?Supply the directory containing the original six study files}
output_dir=${2:?Supply a new or empty output directory}
mkdir -p "$output_dir"
export PYTHONPATH="$PWD/python-tools${PYTHONPATH:+:$PYTHONPATH}"
python_bin=${VCC_PYTHON:-.venv/bin/python}
run=("$python_bin" -B scripts/run_python.py -B)
"${run[@]}" scripts/decline_balance_benchmark.py "$raw_dir" results/rb_growth_gate_frozen.json.gz "$output_dir/decline_balance_scores.json.gz"
"${run[@]}" scripts/decline_balance_peer.py "$output_dir/decline_balance_scores.json.gz" "$output_dir/decline_balance_peer_scores.json.gz"
"${run[@]}" scripts/decline_balance_shape.py "$output_dir/decline_balance_scores.json.gz" "$output_dir/decline_balance_shape_scores.json.gz"
for report in decline_balance_scores decline_balance_peer_scores decline_balance_shape_scores; do
    cmp "results/$report.json.gz" "$output_dir/$report.json.gz"
done
"${run[@]}" -m pytest -q -p no:cacheprovider tests/test_decline_balance.py tests/decline_balance_peer_test.py tests/decline_balance_shape_test.py

#!/usr/bin/env bash
set -euo pipefail
raw=${1:?Supply the directory containing LDS-1403, LDS-1405 and LDS-1407}
out=${2:?Supply an output directory}
mkdir -p "$out"
export PYTHONPATH="$PWD/src:$PWD/python-tools:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
run(){ "${RUNTIME_PYTHON:-.venv/bin/python}" -B scripts/run_python.py -B "$@"; }
run scripts/rb_rebound_72.py "$raw" results "$out/rb_rebound_72_frozen.json.gz"
cmp "$out/rb_rebound_72_frozen.json.gz" results/rb_rebound_72_frozen.json.gz
run scripts/rb_rebound_72_score.py "$raw" "$out/rb_rebound_72_frozen.json.gz" "$out/rb_rebound_72_scores.json.gz"
cmp "$out/rb_rebound_72_scores.json.gz" results/rb_rebound_72_scores.json.gz
run scripts/rb_rebound_72_compounds.py freeze results "$out/rb_rebound_72_compounds_frozen.json.gz"
cmp "$out/rb_rebound_72_compounds_frozen.json.gz" results/rb_rebound_72_compounds_frozen.json.gz
run scripts/rb_rebound_72_compounds.py score "$raw" "$out/rb_rebound_72_compounds_scores.json.gz" --frozen "$out/rb_rebound_72_compounds_frozen.json.gz"
cmp "$out/rb_rebound_72_compounds_scores.json.gz" results/rb_rebound_72_compounds_scores.json.gz
run scripts/rb_rebound_72_threshold.py "$raw" "$out/rb_rebound_72_frozen.json.gz" "$out/rb_rebound_72_threshold.json.gz"
cmp "$out/rb_rebound_72_threshold.json.gz" results/rb_rebound_72_threshold.json.gz
run scripts/rb_rebound_72_vehicle.py freeze "$raw" "$out/rb_rebound_72_vehicle_frozen.json.gz"
cmp "$out/rb_rebound_72_vehicle_frozen.json.gz" results/rb_rebound_72_vehicle_frozen.json.gz
run scripts/rb_rebound_72_vehicle.py score "$raw" "$out/rb_rebound_72_vehicle_scores.json.gz" --frozen "$out/rb_rebound_72_vehicle_frozen.json.gz"
cmp "$out/rb_rebound_72_vehicle_scores.json.gz" results/rb_rebound_72_vehicle_scores.json.gz

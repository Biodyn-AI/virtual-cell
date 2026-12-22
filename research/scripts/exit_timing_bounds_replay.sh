#!/usr/bin/env bash
# Use the pinned Linux runtime from the base release for exact reconstruction.
set -euo pipefail
raw=$(cd "$1" && pwd)
mkdir "$2"
stage=$(cd "$2" && pwd)
export PYTHONPATH="$PWD/python-tools${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$stage" PYTHONDONTWRITEBYTECODE=1
py=${RUNTIME_PYTHON:-.venv/bin/python}
run(){ "$py" -B scripts/run_python.py -B "$@"; }
paired="$raw/41586_2023_6274_MOESM16_ESM.xlsx"
run scripts/phase_exit_landmark.py prepare "$raw" "$paired" "$stage/phase.json.gz"
run scripts/exit_timing_bounds.py "$paired" "$stage/phase.json.gz" results/phase_exit_landmark_frozen.json.gz \
    results/cdk2_exit_frozen.json.gz "$stage/exit_timing_bounds.json.gz"
cmp results/exit_timing_bounds.json.gz "$stage/exit_timing_bounds.json.gz"
sha256sum "$stage/exit_timing_bounds.json.gz"

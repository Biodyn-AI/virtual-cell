#!/bin/sh
# Recompute from the six checksum-pinned original workbooks. Run from the repository root.
set -eu
raw=$(cd "$1" && pwd)
destination=$2
mkdir -p "$destination"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/python-tools${PYTHONPATH:+:$PYTHONPATH}"
py=${RUNTIME_PYTHON:-.venv/bin/python}
"$py" -B scripts/run_python.py -B scripts/death_benchmark_counts.py "$raw" "$destination/death_benchmark_counts.json.gz"
cmp results/death_benchmark_counts.json.gz "$destination/death_benchmark_counts.json.gz"
sha256sum "$destination/death_benchmark_counts.json.gz"

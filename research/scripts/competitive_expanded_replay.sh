#!/usr/bin/env bash
# Rebuild the competing maps and final scores using only the archived measured cohorts.
set -euo pipefail
p=$(cd "$(dirname "$0")/.." && pwd)
raw=$(cd "${1:?expanded USB archive}" && pwd)
liu=$(cd "${2:?Arc reference raw source directory}" && pwd)
mkdir -p "${3:?fresh scratch directory}/results"
b=$(cd "$3" && pwd)
out="$b/results"
for part in source development validation test; do ln -s "$raw/raw/$part.npz" "$b/$part.npz"; done
cp "$p/results/competitive_expanded_split.json" "$out/"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
py=${PYTHON:-python}
cd "$p"
"$py" -B scripts/competitive_expanded.py freeze "$b" "$out"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "${LIU_PYTHON:-$py}" -B scripts/competitive_expanded_liu.py "$b" "$out/competitive_expanded_split.json" "$liu" "$b/liu_bank.npz" "$out/competitive_expanded_liu_frozen.json.gz"
"$py" -B scripts/competitive_expanded_calibrate.py "$b" "$out"
"$py" -B scripts/competitive_expanded.py score "$b" "$out" --liu-bank "$b/liu_bank.npz"
"$py" -B scripts/predict_expanded_stem.py export "$b" "$out" "$b/expanded_fit.npz"
for name in expanded_bank expanded_fit expanded_calibrated liu_bank; do cmp "$b/$name.npz" "$raw/forecasts/$name.npz"; done
for name in frozen liu_frozen calibrated_frozen scores; do cmp "$out/competitive_expanded_$name.json.gz" "$p/results/competitive_expanded_$name.json.gz"; done

#!/usr/bin/env bash
# Replay the two registered source-only predictions, native cell contrasts and matched scores.
set -euo pipefail
archive=${1:?Supply the WTC-11 source archive}
out=${2:?Supply an empty output directory}
py=${WTC_PYTHON:-.venv/bin/python}
mkdir -p "$out"
[[ -z "$(ls -A "$out")" ]]
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$py" -B scripts/competitive_wtc11.py "$archive/package" "$archive/upstream" "$archive/raw/IGVFFI7568FEHI.txt.gz" docs/competitive_wtc11_preregistration.md "$out/frozen"
cmp "$out/frozen/forecasts.npz" "$archive/derived/forecasts.npz"
cmp "$out/frozen/seal.json.gz" "$archive/workspace/results/competitive_wtc11_frozen.json.gz"
"$py" -B scripts/competitive_wtc11_assignments.py "$archive/raw/IGVFFI5102YSIV.pkl" "$archive/raw/IGVFFI7568FEHI.txt.gz" "$archive/raw/competitive_wtc11_assignments_axes.h5" "$archive/raw/IGVFFI7586HWIH.h5" "$out/assignments.npz"
cmp "$out/assignments.npz" "$archive/derived/competitive_wtc11_assignments.npz"
mkdir "$out/observed"
"$py" -B scripts/competitive_wtc11_score.py aggregate "$archive/raw/IGVFFI7586HWIH.h5" "$out/assignments.npz" "$out/frozen" "$out/observed"
cmp "$out/observed/observed.npz" "$archive/derived/observed.npz"
"$py" -B scripts/competitive_wtc11_score.py score "$out/frozen" "$out/observed" "$out/scores.json.gz" --conditional "$archive/derived/conditional.npz"
cmp "$out/scores.json.gz" "$archive/workspace/results/competitive_wtc11_scores.json.gz"
"$py" -B -m pytest -q -p no:cacheprovider tests/test_competitive_wtc11.py tests/test_competitive_wtc11_score.py tests/test_competitive_wtc11_assignments.py

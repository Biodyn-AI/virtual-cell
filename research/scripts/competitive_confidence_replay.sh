#!/usr/bin/env bash
set -euo pipefail
parent=$(realpath "${1:?supply archived DE model with external raw and subsets}")
archive=$(realpath "${2:?supply confidence archive}")
out=$(realpath -m "${3:?supply an empty output directory}"); mkdir -p "$out"
[[ -z "$(ls -A "$out")" ]]
export PYTHONPATH="$PWD/scripts:$PWD/python-tools:$PWD/src:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${VHC_PYTHON:-.venv/bin/python}
run(){ "$py" -B scripts/competitive_confidence.py "$@"; }
p=competitive_confidence
run features "$parent/raw" "$parent/subsets" "$out/${p}_features.json.gz" --export "$out/model.npz"
run validation "$out/${p}_features.json.gz" "results/competitive_de_rank_joint_validation.json.gz" "$out/${p}_validation.json.gz"
run test "$out/${p}_features.json.gz" "results/competitive_de_rank_joint_test.json.gz" "$out/${p}_test.json.gz" "$out/${p}_validation.json.gz" "results/competitive_luan_des_verified.json.gz" "results/competitive_luan_scores.json.gz"
run population "$out/${p}_features.json.gz" "$out/${p}_validation.json.gz" "$out/${p}_test.json.gz" "results/competitive_population_joint_validation.json.gz" "results/competitive_population_joint_test.json.gz" "$out/${p}_population.json.gz"
run panel "$out/model.npz" "$archive/example-donors.npz" "$out/panel-smoke.json.gz"
for f in "$out"/competitive_confidence*.gz; do cmp "$f" "results/$(basename "$f")"; sha256sum "$f"; done
cmp "$out/model.npz" "$archive/model.npz"; cmp "$out/panel-smoke.json.gz" "$archive/panel-smoke.json.gz"

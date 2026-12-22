#!/usr/bin/env bash
set -euo pipefail
raw=$(realpath "${1:?supply input directory}")
train=$(realpath "${2:?supply complete original TRAIN byte ranges}")
test=$(realpath "${3:?supply complete original TEST byte ranges}")
out=$(realpath -m "${4:?supply new run directory}")
mkdir -p "$out"
[[ -z "$(ls -A "$out")" ]] || { echo 'Output must be empty' >&2; exit 2; }
mkdir "$out/tmp" "$out/raw"
for asset in 760514_file02.zip arc_cell_eval_066.zip official_train_means.npz official_test_means.npz kolf.npz competitive_arc_reference_test100.npz tail.npz; do
  ln -s "$raw/$asset" "$out/raw/$asset"
done
export PYTHONPATH="$PWD/scripts:$PWD/src:$PWD/python-tools:${PYTHONPATH:-}"
export TMPDIR="$out/tmp" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 POLARS_MAX_THREADS=2 PYTHONDONTWRITEBYTECODE=1
py=${VHC_PYTHON:-.venv/bin/python}
run(){ "$py" -B "$@"; }
run scripts/competitive_luan_control.py "$train" "$out/raw/luan_train_control.npz"
cmp "$raw/luan_train_control.npz" "$out/raw/luan_train_control.npz"
run scripts/competitive_luan.py "$out/raw" "$out/competitive_luan_scores.json.gz"
run scripts/competitive_luan_de.py "$out/raw" "$train" "$test" "$out/exact-de.npz"
run scripts/competitive_luan_float32.py "$out/raw" "$out/exact-de.npz" "$train" "$test" "$out/precision.npz" "$out/competitive_luan_precision.json.gz"
run scripts/competitive_luan_des.py "$out/exact-de.npz" "$out/raw" "$out/competitive_luan_scores.json.gz" "$out/competitive_luan_des_verified.json.gz" --precision "$out/precision.npz"
run scripts/competitive_luan_ties.py "$out/exact-de.npz" "$out/precision.npz" "$out/competitive_luan_ties.json.gz"
for f in "$out"/competitive_luan*.json.gz; do cmp "$f" "results/$(basename "$f")"; sha256sum "$f"; done

#!/usr/bin/env bash
set -euo pipefail
raw=$(realpath "${1:?supply source matrices, official targets and archived historical evaluator}")
train=$(realpath "${2:?supply complete original TRAIN byte ranges}")
validation=$(realpath "${3:?supply complete original VALIDATION byte ranges}")
reference=$(realpath "${4:?supply original test DE, corrections and Luan score receipts}")
centered=$(realpath "${5:?supply the fixed centered model means on validation and test}")
out=$(realpath -m "${6:?supply a new empty output directory}")
mkdir -p "$out"
[[ -z "$(ls -A "$out")" ]] || { echo 'Output must be empty' >&2; exit 2; }
mkdir "$out/tmp"
export PYTHONPATH="$PWD/scripts:$PWD/src:$PWD/python-tools:${PYTHONPATH:-}"
export TMPDIR="$out/tmp" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 PYTHONDONTWRITEBYTECODE=1
py=${VHC_PYTHON:-.venv/bin/python}
run(){ "$py" -B "$@"; }
validation_source=()
if [[ "${VHC_VALIDATION_FROM_GCS:-0}" = 1 ]]; then validation_source=(--memory-source); fi
run scripts/competitive_de_rank_cells.py "$train" "$raw/pert_counts_Training.csv" "$raw/nour.npz" train "$out/train.npz"
run scripts/competitive_de_rank.py "$raw" "$out/train.npz" "$out/frozen.npz" "$out/competitive_de_rank_frozen.json.gz"
run scripts/competitive_de_rank_cells.py "$validation" "$raw/pert_counts_Validation.csv" "$raw/nour.npz" validation "$out/validation.npz" "${validation_source[@]}"
score_family(){
  local prefix=$1 bank=$2
  local seal="$out/${prefix}_frozen.json.gz" choice="$out/${prefix}_selected.json.gz"
  run scripts/competitive_de_rank_predictions.py "$bank" "$seal" "$train" "$raw/pert_counts_Validation.csv" validation "$out/${prefix}_pred_validation.npz"
  run scripts/competitive_de_rank_score.py "$raw" "$bank" "$seal" "$out/${prefix}_pred_validation.npz" "$out/validation.npz" "$raw/official_validation_means.npz" validation "$out/${prefix}_validation.json.gz" "$choice"
  run scripts/competitive_de_rank_predictions.py "$bank" "$seal" "$train" "$raw/pert_counts_Test.csv" test "$out/${prefix}_pred_test.npz" --selection "$choice"
  run scripts/competitive_de_rank_score.py "$raw" "$bank" "$seal" "$out/${prefix}_pred_test.npz" "$reference/exact-de.npz" "$raw/official_test_means.npz" test "$out/${prefix}_test.json.gz" "$choice" --luan "$reference/competitive_luan_des_verified.json.gz" --corrections "$reference/precision.npz"
}
score_family competitive_de_rank "$out/frozen.npz"
run scripts/competitive_de_rank_predict.py export "$raw/nour.npz" "$out/train.npz" "$out/competitive_de_rank_frozen.json.gz" "$out/competitive_de_rank_selected.json.gz" "$out/inference.npz"
run scripts/competitive_de_rank_joint.py "$out/frozen.npz" "$out/competitive_de_rank_frozen.json.gz" "$out/competitive_de_rank_selected.json.gz" "$centered" "$out/joint.npz" "$out/competitive_de_rank_joint_frozen.json.gz"
score_family competitive_de_rank_joint "$out/joint.npz"
for f in "$out"/competitive_de_rank*.json.gz; do cmp "$f" "results/$(basename "$f")"; sha256sum "$f"; done

#!/usr/bin/env bash
set -euo pipefail
raw=$(realpath "${1:?input matrices, official split IDs, cell-eval source}")
subsets=$(realpath "${2:?three KOLF and Feng source run partitions}")
train=$(realpath "${3:?original TRAIN byte ranges}")
reference=$(realpath "${4:?test reference results}")
prior=$(realpath "${5:?directory containing verified direct and joint outputs}")
centered=$(realpath "${6:?centered forecast bank}")
tail=$(realpath "${7:?centered model parameters}")
out=$(realpath -m "${8:?new empty output directory}"); mkdir -p "$out"
[[ -z "$(ls -A "$out")" ]] || { echo 'Output must be empty' >&2; exit 2; }
mkdir "$out/tmp"
export PYTHONPATH="$PWD/scripts:$PWD/src:$PWD/python-tools:${PYTHONPATH:-}" TMPDIR="$out/tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 PYTHONDONTWRITEBYTECODE=1
py=${VHC_PYTHON:-.venv/bin/python}
run(){ "$py" -B "$@"; }
prefix=competitive_de_rank_abundance
seal="$out/${prefix}_frozen.json.gz"; bank="$out/abundance.npz"
run scripts/competitive_de_rank_abundance.py "$raw" "$subsets" "$prior/train.npz" "$centered" "$tail" "$prior/competitive_de_rank_joint_selected.json.gz" "$bank" "$seal"
for split in oof validation; do
  source=validation; names=Validation
  if [[ "$split" = oof ]]; then source=train; names=Training; fi
  run scripts/competitive_de_rank_predictions.py "$bank" "$seal" "$train" "$raw/pert_counts_$names.csv" "$split" "$out/pred-$split.npz"
  run scripts/competitive_de_rank_score.py "$raw" "$bank" "$seal" "$out/pred-$split.npz" "$prior/$source.npz" "$raw/official_${source}_means.npz" "$split" "$out/${prefix}_${split}.json.gz" "$out/${prefix}_${split}_selected.json.gz"
done
gate="$out/${prefix}_gate.json.gz"
run scripts/competitive_de_rank_abundance_gate.py "$seal" "$out/${prefix}_oof.json.gz" "$out/${prefix}_validation.json.gz" "$gate"
if "$py" -c 'import sys,json,gzip;sys.exit(not json.load(gzip.open(sys.argv[1]))["test_eligible"])' "$gate"; then
  run scripts/competitive_de_rank_predictions.py "$bank" "$seal" "$train" "$raw/pert_counts_Test.csv" test "$out/pred-test.npz" --selection "$gate"
  run scripts/competitive_de_rank_score.py "$raw" "$bank" "$seal" "$out/pred-test.npz" "$reference/exact-de.npz" "$raw/official_test_means.npz" test "$out/${prefix}_test.json.gz" "$gate" --luan "$reference/competitive_luan_des_verified.json.gz" --corrections "$reference/precision.npz"
fi
for f in "$out"/competitive_de_rank_abundance*.json.gz; do cmp "$f" "results/$(basename "$f")"; sha256sum "$f"; done

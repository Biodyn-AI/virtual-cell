#!/usr/bin/env bash
# Reconstruct cell-level readouts from the two original H1 count files.
set -euo pipefail
p=$(cd "$(dirname "$0")/.." && pwd)
related=$(cd "${1:?six-donor H1 archive}" && pwd)
reference=$(cd "${2:?Arc original reference archive}" && pwd)
mkdir -p "${3:?fresh scratch directory}/results"
b=$(cd "$3" && pwd)
ln -s "$related/train-ranges" "$b/train-cache"
ln -s "$reference/original-test-ranges" "$b/test-cache"
cd "$p"
cp results/competitive_crispri_genome_frozen.json.gz "$b/results/"
py=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=2
"$py" -B scripts/competitive_heterogeneity.py freeze "$b" "$related/raw/official_train_means.npz" "$related/outputs/kolf.npz" "$b/results"
"$py" -B scripts/competitive_heterogeneity.py score "$b" "$related/raw/official_test_means.npz" "$related/outputs/kolf.npz" "$b/results"
for stage in freeze score; do "$py" -B scripts/competitive_heterogeneity_direct.py "$stage" "$b" "$related/raw/official_train_means.npz" "$b/results"; done
for f in "$b"/results/competitive_heterogeneity*.json.gz; do cmp "$f" "results/${f##*/}"; done

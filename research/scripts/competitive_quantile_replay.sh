#!/usr/bin/env bash
# Refit both quantitative H1 models and score their independent hpES10 transfer.
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
archive=$(cd "${1:?related H1 donor archive}" && pwd)
mkdir -p "${2:?fresh scratch directory}/results"
work=$(cd "$2" && pwd)
cd "$project"
py=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
for model in median quantile; do
    for stage in freeze score; do
        "$py" -B "scripts/competitive_${model}.py" "$stage" "$archive" "$work" "$work/results"
    done
done
"$py" -B scripts/competitive_quantile_external.py "$archive" "$work" "$work/results"
for output in "$work"/results/competitive_*.json.gz; do
    cmp "$output" "results/${output##*/}"
done

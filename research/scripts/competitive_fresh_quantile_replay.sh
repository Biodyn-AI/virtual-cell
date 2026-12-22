#!/usr/bin/env bash
# Seal project and published forecasts before extracting any new receiving outcomes.
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
atlas=$(cd "${1:?original KOLF and Feng archive}" && pwd)
expanded=$(cd "${2:?expanded raw directory}" && pwd)
model=$(cd "${3:?expanded model directory}" && pwd)
upstream=$(cd "${4:?pinned Liu source directory}" && pwd)
mkdir -p "${5:?fresh scratch directory}/results"
work=$(cd "$5" && pwd)
cd "$project"
mkdir "$work/training"
for part in source development validation; do ln -s "$expanded/$part.npz" "$work/training/$part.npz"; done
ln -s "$model/expanded_fit.npz" "$work/training/expanded_fit.npz"
out="$work/results"
for file in competitive_expanded_split.json competitive_crispri_genome_frozen.json.gz competitive_identity_frozen.json.gz competitive_pathway_frozen.json.gz competitive_pathway_kolf_frozen.json.gz; do
    cp "results/$file" "$out/"
done
py=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
"$py" -B scripts/competitive_fresh_quantile.py freeze "$atlas" "$work/training" "$work" "$out"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "${LIU_PYTHON:-$py}" -B scripts/competitive_expanded_liu.py "$work" "$out/competitive_fresh_quantile_split.json" "$upstream" "$work/liu_bank.npz" "$out/competitive_fresh_quantile_liu.json.gz"
"$py" -B scripts/competitive_fresh_quantile.py score "$atlas" "$work/training" "$work" "$out"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "${LIU_PYTHON:-$py}" -B scripts/competitive_expanded_liu.py "$work" "$out/competitive_fresh_quantile_split.json" "$upstream" "$work/matched_liu.npz" "$out/competitive_fresh_quantile_matched_liu.json.gz" --mae-panel "$work/fresh_bank.npz"
"$py" -B scripts/competitive_fresh_quantile.py matched "$atlas" "$work/training" "$work" "$out"
for output in "$out"/competitive_fresh_quantile*; do cmp "$output" "results/${output##*/}"; done

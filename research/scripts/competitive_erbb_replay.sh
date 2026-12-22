#!/usr/bin/env bash
# Replay signaling forecasts and cross-deposit audits from the archived simulations.
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
raw=$(cd "${1:?signaling archive}" && pwd)
mkdir -p "${2:?fresh working directory}" "${3:?fresh results directory}"
scratch=$(cd "$2" && pwd)
out=$(cd "$3" && pwd)
py=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1
for entry in Kemmer Saeki; do ln -s "$raw/$entry" "$scratch/$entry"; done
ln -s "$raw/Imoto" "$scratch/imoto"
for release in "$raw"/executed/competitive_erbb_*.tar.gz; do tar xzf "$release" -C "$scratch"; done
cd "$project"
"$py" -B scripts/competitive_erbb_freeze.py "$scratch" "$out/competitive_erbb_frozen.json"
"$py" -B scripts/competitive_erbb_score.py "$scratch" "$out/competitive_erbb_frozen.json" "$out/competitive_erbb_scores.json"
for endpoint in t47d single; do
  script="scripts/competitive_erbb_${endpoint}.py"
  seal="$out/competitive_erbb_${endpoint}_frozen.json"
  "$py" -B "$script" freeze "$scratch" "$out/competitive_erbb_scores.json" "$seal"
  "$py" -B "$script" score "$scratch" "$seal" "$out/competitive_erbb_${endpoint}_scores.json"
done
"$py" -B scripts/competitive_erbb_rna.py freeze "$scratch/Saeki" "$scratch" "$out/competitive_erbb_rna_frozen.json"
"$py" -B scripts/competitive_erbb_rna.py score "$scratch/Saeki" "$out/competitive_erbb_rna_frozen.json" "$out/competitive_erbb_rna_scores.json"
"$py" -B scripts/competitive_erbb_inhibitors.py freeze "$scratch" "$out" "$out/competitive_erbb_inhibitors_frozen.json"
"$py" -B scripts/competitive_erbb_inhibitors.py score "$scratch" "$out/competitive_erbb_inhibitors_frozen.json" "$out/competitive_erbb_inhibitors_scores.json"
"$py" -B scripts/competitive_erbb_petab.py "$scratch" "$out" "$out/competitive_erbb_petab_scores.json"
"$py" -B scripts/competitive_erbb_assays.py "$scratch/Kemmer" "$out/competitive_erbb_assay_audit.json"
"$py" -B scripts/competitive_erbb_reference_check.py "$scratch" "$out/competitive_erbb_reference_check.json"
for output in "$out"/competitive_erbb_*.json; do cmp "$output" "$project/results/${output##*/}"; done

#!/usr/bin/env bash
set -euo pipefail
if (( $# != 2 )); then
  echo 'Usage: scripts/competitive_ligand_replay.sh RAW_DIR OUTPUT_DIR' >&2
  exit 2
fi
raw=$(cd "$1" && pwd)
mkdir -p "$2"
output=$(cd "$2" && pwd)
project=$(cd "$(dirname "$0")/.." && pwd)
cd "$project"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/competitive_ligand.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
export PYTHONPATH="$scratch/decoder:$PWD/src:$PWD/scripts:$PWD/python-tools"
run=(.venv/bin/python -B scripts/run_python.py -B)
"${run[@]}" -m zipfile -e "$raw/xlrd-2.0.2-py2.py3-none-any.whl" "$scratch/decoder"
# These archives are the separately reproduced Imoto ensemble simulations.
tar -xzf "$raw/competitive_erbb_trajectories.tar.gz" -C "$scratch" members
tar -xzf "$raw/competitive_erbb_extensions.tar.gz" -C "$scratch" extension
"${run[@]}" -m pytest -q -p no:cacheprovider tests/competitive_ligand_test.py
for line in MCF7 T47D HeLa; do
  "${run[@]}" scripts/competitive_ligand_native.py "$raw/t47d.csv" "$line" "$output/competitive_ligand_native_${line}.json.gz" --ccle "$raw"
done
"${run[@]}" scripts/competitive_ligand.py "$raw" "$output" "$scratch" "$output/competitive_ligand_forecasts.json.gz"
"${run[@]}" scripts/competitive_ligand_score.py "$raw" "$output/competitive_ligand_forecasts.json.gz" "$output/competitive_ligand_scores.json.gz"
"${run[@]}" scripts/competitive_ligand_freed.py "$raw" "$output/competitive_ligand_forecasts.json.gz" "$output/competitive_ligand_freed_scores.json.gz"
"${run[@]}" scripts/competitive_ligand_hela.py freeze "$raw" "$output" "$output/competitive_ligand_hela_forecasts.json.gz"
"${run[@]}" scripts/competitive_ligand_hela.py score "$raw" "$output/competitive_ligand_hela_forecasts.json.gz" "$output/competitive_ligand_hela_scores.json.gz"
"${run[@]}" scripts/competitive_ligand_solver.py "$raw" "$output/competitive_ligand_scores.json.gz" "$output/competitive_ligand_solver_check.json.gz"

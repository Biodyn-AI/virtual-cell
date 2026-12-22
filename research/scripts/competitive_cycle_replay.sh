#!/usr/bin/env bash
set -euo pipefail
if (( $# != 2 )); then
  echo 'Usage: scripts/competitive_cycle_replay.sh RAW_DIR OUTPUT_DIR' >&2
  exit 2
fi
raw_dir=$(cd "$1" && pwd)
mkdir -p "$2"
out_dir=$(cd "$2" && pwd)
project_dir=$(cd "$(dirname "$0")/.." && pwd)
cd "$project_dir"
export PYTHONPATH="$PWD/src:$PWD/python-tools:$PWD/scripts"
run=(.venv/bin/python -B scripts/run_python.py -B)
"${run[@]}" -m pytest -q -p no:cacheprovider tests/competitive_cycle_test.py
"${run[@]}" scripts/competitive_cycle.py "$raw_dir" "$raw_dir" "$out_dir/competitive_cycle_frozen.json.gz"
"${run[@]}" scripts/competitive_cycle_score.py "$raw_dir" "$out_dir/competitive_cycle_frozen.json.gz" "$out_dir/competitive_cycle_ginzberg_scores.json.gz"
"${run[@]}" scripts/competitive_cycle_mass.py freeze "$raw_dir" "$out_dir/competitive_cycle_frozen.json.gz" "$out_dir/competitive_cycle_mass_frozen.json.gz"
"${run[@]}" scripts/competitive_cycle_mass.py score "$raw_dir" "$out_dir/competitive_cycle_mass_frozen.json.gz" "$out_dir/competitive_cycle_mass_scores.json.gz"
"${run[@]}" scripts/competitive_cycle_ploidy.py "$out_dir" "$out_dir/competitive_cycle_ploidy_frozen.json.gz"
"${run[@]}" scripts/competitive_cycle_ploidy_score.py "$raw_dir" "$out_dir/competitive_cycle_ploidy_frozen.json.gz" "$out_dir/competitive_cycle_ploidy_scores.json.gz"

# Older MATLAB MCOS tables need the archived Linux/Python 3.11 decoder and h5py wheel.
# Extract into temporary storage instead of modifying the environment on the persistent volume.
decoder_dir=$(mktemp -d "${TMPDIR:-/tmp}/competitive-cycle-decoder.XXXXXX")
trap 'rm -rf "$decoder_dir"' EXIT
mat_wheel="$raw_dir/mat_io-1.0.2-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl"
h5_wheel="$raw_dir/h5py-3.15.1-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
echo "0d46e63568f8be6a588256c6bef722029a1d75812c37a4ae6dfd50358b15c573  $mat_wheel" | sha256sum --check --status
echo "5b849ba619a066196169763c33f9f0f02e381156d61c03e000bb0100f9950faf  $h5_wheel" | sha256sum --check --status
"${run[@]}" -m zipfile -e "$mat_wheel" "$decoder_dir"
"${run[@]}" -m zipfile -e "$h5_wheel" "$decoder_dir"
export PYTHONPATH="$decoder_dir:$PYTHONPATH"
"${run[@]}" scripts/competitive_cycle_early_growth.py freeze "$raw_dir" "$out_dir/competitive_cycle_frozen.json.gz" "$out_dir/competitive_cycle_growth_frozen.json.gz"
"${run[@]}" scripts/competitive_cycle_early_growth.py score "$raw_dir" "$out_dir/competitive_cycle_growth_frozen.json.gz" "$out_dir/competitive_cycle_growth_scores.json.gz"
"${run[@]}" scripts/competitive_cycle_lang.py "$raw_dir" "$out_dir" "$out_dir/competitive_cycle_lang_scores.json.gz"

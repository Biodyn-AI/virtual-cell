#!/usr/bin/env bash
# Recompute a fixed-reference forecast for the final donor population before extracting held RNA.
set -euo pipefail
archive=${1:?median-reference archive}
out=${2:?new absolute output}
: "${PYTHON:=python}"
mkdir -p "$out/work" "$out/results"
cp -a "$archive/workspace/results/." "$out/results/"
script=scripts/competitive_feng_median30.py
"$PYTHON" -B "$script" freeze "$archive/raw" "$archive/liu" "$archive/pilot" "$out/work" "$out/results"
cmp "$out/work/bank.npz" "$archive/derived/bank.npz"
cmp "$out/results/competitive_feng_median30_frozen.json.gz" "$archive/receipts/competitive_feng_median30_frozen.json.gz"
"$PYTHON" -B "$script" export "$archive/raw" "$archive/liu" "$archive/pilot" "$out/work" "$out/results"
cmp "$out/work/portable.npz" "$archive/derived/portable.npz"
cmp "$out/results/competitive_feng_median30_portable.json.gz" "$archive/receipts/competitive_feng_median30_portable.json.gz"
"$PYTHON" -B "$script" score "$archive/raw" "$out/work" "$out/results"
cmp "$out/work/observed.npz" "$archive/derived/observed.npz"
cmp "$out/results/competitive_feng_median30_scores.json.gz" "$archive/receipts/competitive_feng_median30_scores.json.gz"
# Scorecard tests use the original results location; only now introduce these held scores there.
cp "$out/results/competitive_feng_median30_scores.json.gz" "$out/results/competitive_feng_median30_frozen.json.gz" results/
"$PYTHON" -B -m pytest -q -p no:cacheprovider tests/test_competitive_feng_median30.py tests/test_competitive_scorecard_feng30.py

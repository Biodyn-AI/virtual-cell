#!/usr/bin/env bash
# Replay the registered validation and held comparison inside the archived Linux runtime.
set -euo pipefail
archive=${1:?Feng covariance archive}
out=${2:?new output directory}
: "${PYTHON:=python}"
mkdir -p "$out/donor" "$out/work" "$out/results"
cp -a "$archive/workspace/results/." "$out/results/"
for f in "$archive"/raw/nour*; do ln -s "$f" "$out/donor/"; done
script=scripts/competitive_feng_denoise30.py
"$PYTHON" -B "$script" prepare "$out/donor" "$archive/training" "$out/work" "$out/results"
"$PYTHON" -B "$script" freeze "$out/work" "$archive/liu" "$out/results"
for name in fit source project panel liu bank; do cmp "$out/work/$name.npz" "$archive/derived/$name.npz"; done
for step in validation liu frozen; do cmp "$out/results/competitive_feng_denoise30_$step.json.gz" "$archive/receipts/competitive_feng_denoise30_$step.json.gz"; done
"$PYTHON" -B "$script" score "$archive/raw" "$out/work" "$out/results"
cmp "$out/work/observed.npz" "$archive/derived/observed.npz"
cmp "$out/results/competitive_feng_denoise30_scores.json.gz" "$archive/receipts/competitive_feng_denoise30_scores.json.gz"
"$PYTHON" -B -m pytest -q -p no:cacheprovider tests/test_competitive_feng_denoise30.py

#!/usr/bin/env bash
# Refit and rescore the expanded intervention experiment using only this archive.
set -euo pipefail
archive=${1:?Feng expanded archive}
out=${2:?new output directory}
: "${PYTHON:=python}"
mkdir -p "$out/work" "$out/results"
cp -a "$archive/workspace/results/." "$out/results/"
script=scripts/competitive_feng_expand30.py
"$PYTHON" -B "$script" prepare "$archive/raw" "$archive/training" "$out/work" "$out/results"
"$PYTHON" -B "$script" estimate "$archive/training" "$out/work" "$out/results"
"$PYTHON" -B "$script" freeze "$archive/liu" "$out/work" "$out/results"
for file in fit project panel bank original/liu expanded/liu; do
    cmp "$out/work/$file.npz" "$archive/derived/$file.npz"
done
for step in roster validation liu_original liu_expanded frozen; do
    cmp "$out/results/competitive_feng_expand30_$step.json.gz" "$archive/receipts/competitive_feng_expand30_$step.json.gz"
done
"$PYTHON" -B "$script" score "$archive/raw" "$out/work" "$out/results"
cmp "$out/work/observed.npz" "$archive/derived/observed.npz"
cmp "$out/results/competitive_feng_expand30_scores.json.gz" "$archive/receipts/competitive_feng_expand30_scores.json.gz"
"$PYTHON" -B "$script" diagnose "$out/work" "$out/results"
cmp "$out/results/competitive_feng_expand30_diagnostic.json.gz" "$archive/receipts/competitive_feng_expand30_diagnostic.json.gz"
"$PYTHON" -B -m pytest -q -p no:cacheprovider tests/test_competitive_feng_expand30.py

#!/usr/bin/env bash
# Rebuild all donor-only forecasts, calibrate in the IGVF study, then open the Turin outcomes.
set -euo pipefail
: "${PYTHON:=python}"
de=${1:?DE-rank package}
liu=${2:?pinned Liu code directory}
pilot=${3:?IGVF archive}
quant=${4:?H1 conditional-median archive}
turin=${5:?Turin archive}
out=${6:?new writable output directory}
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PYTHON" -B scripts/competitive_turin.py basis "$de" "$liu" "$pilot/workspace/results/competitive_wtc11_frozen.json.gz" \
    "$quant/quantile_fit.npz" results/competitive_quantile_frozen.json.gz docs/competitive_turin_plan.md "$out"
"$PYTHON" -B scripts/competitive_turin.py calibrate "$out" "$pilot/derived/observed.npz" \
    "$turin/derived/feature-symbols.txt" docs/competitive_turin_plan.md "$out/calibration.json.gz"
cmp "$out/calibration.json.gz" results/competitive_turin_frozen.json.gz
for cohort in turin turin_primed; do
    "$PYTHON" -B scripts/competitive_turin.py score "$out/reserved.npz" "$out/calibration.json.gz" \
        "$turin/derived/$cohort.npz" "$out/$cohort.json.gz"
    cmp "$out/$cohort.json.gz" "results/competitive_${cohort}_scores.json.gz"
done

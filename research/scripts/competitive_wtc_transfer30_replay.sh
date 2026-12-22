#!/usr/bin/env bash
# Rebuild historical held-target and finite-group forecasts on Linux using the archived inputs.
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo "Usage: $0 /absolute/source-archive /absolute/empty-work-directory" >&2
    exit 2
fi
archive=$1
work=$2
if [[ -e "$work" && -n "$(ls -A "$work")" ]]; then
    echo "Output directory must be empty" >&2
    exit 2
fi
mkdir -p "$work"
cd "$archive/workspace"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python_bin=${VCC_PYTHON:-python3}
"$python_bin" scripts/competitive_wtc_transfer30.py freeze "$archive/pilot/observed.npz" "$archive/turin" "$work" docs/competitive_wtc_transfer30_plan.md
"$python_bin" scripts/competitive_wtc_transfer30.py score "$archive/pilot/observed.npz" "$archive/turin" "$work" "$archive/turin" "$work/scores.json.gz"
"$python_bin" scripts/competitive_wtc_transfer30_sampling.py freeze "$archive/raw/IGVFFI7586HWIH.h5" "$archive/pilot/competitive_wtc11_assignments.npz" "$archive/pilot/observed.json.gz" "$work/portable_oof.npz" "$archive/turin" "$archive/controls" docs/competitive_wtc_transfer30_sampling_plan.md "$work/sampling"
"$python_bin" scripts/competitive_wtc_transfer30_sampling.py score "$work/sampling" "$archive/pilot/observed.npz" "$archive/turin" "$work/sampling_scores.json.gz"
for sealed in h1_depth_oof.npz wtc_depth_oof.npz turin.npz portable_oof.npz seal.json.gz scores.json.gz sampling/sampling_seal.json.gz sampling_scores.json.gz; do
    cmp "$archive/derived/$sealed" "$work/$sealed"
done
for sealed in "$archive"/derived/sampling/*.npz; do
    cmp "$sealed" "$work/sampling/${sealed##*/}"
done

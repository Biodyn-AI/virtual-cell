#!/usr/bin/env bash
set -euo pipefail
raw=$(realpath "${1:?Supply the GEO and LINCS source directory}")
prnet=$(realpath "${2:?Supply the official PRnet checkout}")
exports=$(realpath "${3:?Supply the directory with both released cell-line SBMLs}")
out="${4:?Supply an empty output directory}"
mkdir -p "$out"
out=$(realpath "$out")
if test -n "$(ls -A "$out")"; then
    echo 'The replay output directory must be empty' >&2
    exit 2
fi
mkdir -p "$out/working/profiles" "$out/working/tmp"
work="$out/working"
export TMPDIR="$work/tmp" MPLCONFIGDIR="$work/tmp/mpl" NUMBA_CACHE_DIR="$work/tmp/numba"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src:$PWD/python-tools:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
run(){ "${RUNTIME_PYTHON:-.venv/bin/python}" -B scripts/run_python.py -B "$@"; }
published(){ PYTHONPATH="${PRNET_EXTRA_PYTHONPATH:+$PRNET_EXTRA_PYTHONPATH:}$PYTHONPATH" "${PRNET_PYTHON:-python}" -B "$@"; }
published scripts/competitive_perturb_source.py "$raw/Lincs_L1000.h5ad" "$work/subset.npz"
published scripts/competitive_perturb_prnet.py "$prnet" "$work/subset.npz" "$out/competitive_perturb_frozen.json.gz"
for line in MCF7 T47D; do
    run scripts/simulate_palbo_rna.py "$exports/$line-palbo.xml.gz" 16 48 120 --out "$work/profiles/$line-forecast.json"
done
run scripts/simulate_palbo_rna.py "$exports/T47D-palbo.xml.gz" 0 12 24 48 120 --out "$work/profiles/T47D-published.json"
run scripts/competitive_perturb_score.py "$raw" "$out/competitive_perturb_frozen.json.gz" "$work/profiles" results "$out/competitive_perturb_scores.json.gz"
run scripts/competitive_perturb_donor.py "$raw" results "$out/competitive_perturb_frozen.json.gz" "$work/profiles" "$out/competitive_perturb_donor_frozen.json.gz"
run scripts/competitive_perturb_challenge.py "$raw" "$out/competitive_perturb_donor_frozen.json.gz" "$out/competitive_perturb_frozen.json.gz" "$out/competitive_perturb_scores.json.gz" "$work/profiles" results "$out/competitive_perturb_donor_scores.json.gz"
run scripts/competitive_perturb_day5.py freeze "$out/competitive_perturb_donor_frozen.json.gz" "$out/competitive_perturb_frozen.json.gz" "$out/competitive_perturb_scores.json.gz" results "$out/competitive_perturb_day5_frozen.json.gz"
run scripts/competitive_perturb_day5.py score "$raw" "$out/competitive_perturb_day5_frozen.json.gz" "$out/competitive_perturb_day5_scores.json.gz"
for artifact in "$out"/competitive_perturb_*.json.gz; do
    cmp "$artifact" "results/$(basename "$artifact")"
    sha256sum "$artifact"
done

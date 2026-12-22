#!/usr/bin/env bash
# From the checkout or standalone portable directory, pass original raw, Min donor ledger, and a fresh output destination.
set -euo pipefail
raw=${1:?original Arora CSV directory}
min_donors=${2:?Min donor history ledger}
out=${3:?output directory}
mkdir -p "$out"
py=${RUNTIME_PYTHON:-.venv/bin/python}
export PYTHONPATH="$PWD/src:$PWD/python-tools${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
run(){ "$py" -B scripts/run_python.py -B "$@"; }
for cohort in mammary retinal; do
  key=mammary_clock_external
  flags=()
  if [[ $cohort == retinal ]]; then key+=_retinal; flags=(--retinal); fi
  base="$out/$key"
  run scripts/mammary_clock_external.py prepare "$raw" "${base}_observed.json.gz" "${flags[@]}"
  run scripts/mammary_clock_external.py score "${base}_observed.json.gz" results/rb_cdk2_cross_lab_frozen.json.gz results/hms_mitosis_clock_frozen.json.gz "${base}_scores.json.gz"
  run scripts/mammary_clock_external_history.py "${base}_observed.json.gz" results/daughter_reporter_history_frozen.json.gz "${base}_history.json.gz"
  run scripts/mammary_clock_external_neighbors.py "${base}_observed.json.gz" "${base}_history.json.gz" "$min_donors" "${base}_neighbors.json.gz"
done

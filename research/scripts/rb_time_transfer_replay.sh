#!/usr/bin/env bash
set -euo pipefail
raw=${1:?Supply directory with the three LINCS nuclear archives}
out=${2:?Supply results directory}
reference=${3:-results/rb_response_frozen.json.gz}
mkdir -p "$out"
run(){ "${RUNTIME_PYTHON:-.venv/bin/python}" -B scripts/run_python.py -B "$@"; }
plates=rb_time_transfer_plates.json.gz
scores=rb_time_transfer_scores.json.gz
vehicle=rb_time_vehicle_scores.json.gz
run scripts/rb_time_transfer.py prepare "$raw" results/rb_growth_gate_frozen.json.gz "$out/$plates"
run scripts/rb_time_transfer.py score "$out/$plates" "$reference" "$out/$scores"
run scripts/rb_vehicle_reference.py "$raw" "$out/$plates" "$reference" "$out/$vehicle"
phase=rb_phase_mixture_scores.json.gz
run scripts/rb_phase_mixture.py "$raw" "$out/$plates" "$out/$phase"
for artifact in "$plates" "$scores" "$vehicle" "$phase"; do
    cmp "$out/$artifact" "results/$artifact"
done

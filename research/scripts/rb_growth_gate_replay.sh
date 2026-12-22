#!/usr/bin/env bash
# Run at the repository root with the four raw Harvard archives and the frozen SBML.
set -euo pipefail
raw=$(cd "$1" && pwd)
sbml=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
mkdir "$3"
stage=$(cd "$3" && pwd)
export PYTHONPATH="$PWD/src:$PWD/python-tools${PYTHONPATH:+:$PYTHONPATH}" TMPDIR="$stage" PYTHONDONTWRITEBYTECODE=1
py=${RUNTIME_PYTHON:-.venv/bin/python}
run(){ "$py" -B scripts/run_python.py -B "scripts/rb_growth_gate_$1.py" "${@:2}"; }
expected(){ sha256sum "results/rb_growth_gate_$1.json.gz" | cut -d' ' -f1; }
native="$stage/rb_growth_gate_native.json.gz"
dense="$stage/rb_growth_gate_dense.json.gz"
frozen="$stage/rb_growth_gate_frozen.json.gz"
calibrated="$stage/rb_growth_gate_calibrated.json.gz"
run native "$sbml" "$native"
run model "$raw/HMS_Dataset_20304.zip" results/hms_mitosis_clock_frozen.json.gz "$native" "$frozen"
run score "$raw" "$frozen" results/hms48_source_transfer.json "$stage/rb_growth_gate_scores.json.gz" --sha256 "$(expected frozen)"
run native "$sbml" "$dense" --dense
run calibration freeze "$frozen" "$dense" "$calibrated"
run calibration score "$raw" "$frozen" "$calibrated" "$stage/rb_growth_gate_calibration_scores.json.gz" --sha256 "$(expected calibrated)"
for path in "$stage"/rb_growth_gate_*.json.gz; do
    cmp "$path" "results/$(basename "$path")"
    sha256sum "$path"
done

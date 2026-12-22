#!/usr/bin/env bash
# Run from the repository root with the source archive and a new scratch directory.
set -euo pipefail
raw=$(cd "$1" && pwd)
mkdir "$2"
scratch=$(cd "$2" && pwd)
export PYTHONPATH="$PWD/src:$PWD/python-tools${PYTHONPATH:+:$PYTHONPATH}" TMPDIR="$scratch" PYTHONDONTWRITEBYTECODE=1
py=${RUNTIME_PYTHON:-.venv/bin/python}
run(){ "$py" -B scripts/run_python.py -B "scripts/rb_response_$1.py" "${@:2}"; }
native="$scratch/rb_response_native.json.gz"
frozen="$scratch/rb_response_frozen.json.gz"
scores="$scratch/rb_response_scores.json.gz"
run native "$raw/hms/flat90-pol2.xml.gz" "$native"
run model "$raw/hms/HMS_Dataset_20304.zip" "$native" results/rb_growth_gate_frozen.json.gz results/rb_growth_gate_dense.json.gz "$frozen"
run score "$frozen" "$raw/hms" "$raw/min" "$raw/cornwell/41586_2023_6274_MOESM10_ESM.xlsx" results "$scores"
release="$scratch/rb_response_release_frozen.json.gz"
release_scores="$scratch/rb_response_release_scores.json.gz"
acute="$scratch/rb_response_acute_frozen.json.gz"
acute_scores="$scratch/rb_response_acute_scores.json.gz"
phase_scores="$scratch/rb_response_phase_scores.json.gz"
run release freeze "$raw/hms/flat90-pol2.xml.gz" "$frozen" "$release"
run release score "$release" results "$raw/min" "$release_scores" --sha256 c26f5ee59f048f5c1dea60827fd32ce6fa0a8bbb5e610aa4fe97a6ab2a33e77e
run release freeze "$raw/hms/flat90-pol2.xml.gz" "$frozen" "$acute" --acute
# PDF pages 6–7 contain these two JPEGs as their original DCT streams.
"$py" - "$raw/kim" <<'PYVERIFY'
import hashlib,sys
from pathlib import Path
root=Path(sys.argv[1])
pdf=(root/"PMC12279939.1.pdf").read_bytes()
if hashlib.sha256(pdf).hexdigest()!="1103db04e2707870ec4c7dfd6c1b60895fb82cd96f346a2f1621a05a67d10528":
    raise ValueError("Unexpected publisher PDF")
for figure in ("fig-000.jpg","fig-001.jpg"):
    if pdf.count((root/figure).read_bytes())!=1:
        raise ValueError("Histogram figure could not be identified in the publisher PDF")
PYVERIFY
run acute_score "$raw/kim" "$acute" "$frozen" "$acute_scores"
run phase_score "$raw/kim/fig-000.jpg" "$acute" "$frozen" "$phase_scores"
for path in "$native" "$frozen" "$scores" "$release" "$release_scores" "$acute" "$acute_scores" "$phase_scores"; do
    cmp "$path" "results/$(basename "$path")"
    sha256sum "$path"
done
run predict --method native_vehicle_floor --dose-um 1 --hours 48 --target-vehicle-q05 .05281923214962667
run predict --method native_nominal --dose-um 1 --hours 1 --phase G1 --g1-low-ratio .414

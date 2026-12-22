#!/usr/bin/env bash
# Run from the repository root. The raw directory contains original Cornwell
# workbooks 11, 12, 19 and 23. The paired workbook (16) is supplied separately.
set -euo pipefail
raw=$(cd "$1" && pwd)
paired=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
mkdir "$3"
stage=$(cd "$3" && pwd)
mkdir "$stage/out"
out="$stage/out"
export PYTHONPATH="$PWD/python-tools${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$stage" PYTHONDONTWRITEBYTECODE=1
py=${RUNTIME_PYTHON:-.venv/bin/python}
run(){ "$py" -B scripts/run_python.py -B "scripts/$1.py" "${@:2}"; }
hash(){ sha256sum "results/$(basename "$1")" | cut -d' ' -f1; }
hu="$raw/41586_2023_6274_MOESM11_ESM.xlsx"
thy="$raw/41586_2023_6274_MOESM19_ESM.xlsx"
donors=results/daughter_fates_frozen.json.gz
prior=results/daughter_competing_hazards_frozen.json.gz
table="$stage/observations.json.gz"
run cdk2_exit_source "$paired" "$hu" "$thy" "$table"
fit="$out/cdk2_exit_frozen.json.gz"
run cdk2_exit_benchmark freeze "$table" "$fit"
run cdk2_exit_benchmark score "$table" "$fit" "$donors" "$prior" "$out/cdk2_exit_scores.json.gz" --sha256 "$(hash "$fit")"
fit="$out/phase_exit_across_lines_frozen.json.gz"
run phase_exit_across_lines freeze "$raw" "$fit"
run phase_exit_across_lines score "$paired" "$fit" "$out/phase_exit_across_lines_scores.json.gz" --sha256 "$(hash "$fit")"
fit="$out/pulse_exit_calibration_frozen.json.gz"
run pulse_exit_calibration freeze "$hu" "$thy" results/phase_exit_challenge_early.json.gz "$fit"
run pulse_exit_calibration score "$hu" "$thy" "$fit" "$out/pulse_exit_calibration_scores.json.gz" --sha256 "$(hash "$fit")"
fit="$out/phase_exit_landmark_frozen.json.gz"
table="$stage/prephase.json.gz"
run phase_exit_landmark prepare "$raw" "$paired" "$table"
run phase_exit_landmark freeze "$table" "$fit"
run phase_exit_landmark score "$table" "$fit" "$donors" "$prior" "$out/phase_exit_landmark_scores.json.gz" --sha256 "$(hash "$fit")"
fit="$out/terminal_exit_frozen.json.gz"
table="$stage/terminal.json.gz"
run terminal_exit_audit prepare "$paired" "$table"
run terminal_exit_audit freeze "$table" "$fit"
run terminal_exit_audit score "$table" "$fit" "$out/terminal_exit_scores.json.gz" --sha256 "$(hash "$fit")"
run terminal_exit_audit predict "$fit" --arm MEKi --hour 8.6 --age 12.6 --cdk2 .85
for file in "$out"/*.gz; do
    cmp "$file" "results/$(basename "$file")"
    sha256sum "$file"
done

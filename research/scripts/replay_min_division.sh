#!/bin/sh
# Run at the project root with Min's original RARs and the two independent cohorts.
# Arguments: Min raw directory, Clemson XML directory, Cornwell source workbook, new scratch directory.
set -eu
raw=$(cd "$1" && pwd)
clemson=$(cd "$2" && pwd)
cornwell=$(cd "$(dirname "$3")" && pwd)/$(basename "$3")
mkdir "$4"
stage=$(cd "$4" && pwd)
project=$(pwd)
py=${RUNTIME_PYTHON:-.venv/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$stage"
run(){ "$py" -B scripts/run_python.py -B "$@"; }
mkdir "$stage/members" "$stage/ledgers" "$stage/out"
(cd "$stage/members" && cmake -E tar xf "$raw/Figure_1_SlowCycling.rar" && cmake -E tar xf "$raw/Figure_S1_SlowCycling.rar")
movies="$stage/members/Figure_1/Fig1A-F"
for file in "$movies"/cellinfo_*.mat "$stage/members/Figure_S1/S1BC"/IMT_*.mat; do
  name=$(basename "$file" .mat)
  run scripts/min_mitosis_source.py "$file" "$stage/ledgers/$name.json.gz"
done
out="$stage/out"
run scripts/min_mitosis_reporter_audit.py "$movies" "$stage/ledgers" "$out/min_mitosis_reporter_audit.json.gz"
run scripts/hms_mitosis_clock.py freeze "$stage/ledgers" results "$out/hms_mitosis_clock_frozen.json.gz"
run scripts/hms_mitosis_clock.py score "$out/hms_mitosis_clock_frozen.json.gz" results "$out/hms_mitosis_clock_scores.json.gz"
for suffix in "" _tight; do
  tol=1e-8
  if [ "$suffix" = _tight ]; then tol=1e-9; fi
  native="$out/rb_inheritance_native${suffix}.json.gz"
  run scripts/rb_inheritance_native.py "$native" --rtol "$tol"
  for donor in Clemson Min; do
    dataset="$stage/ledgers"
    if [ "$donor" = Clemson ]; then dataset="$clemson"; fi
    name=$(echo "$donor" | tr '[:upper:]' '[:lower:]')
    fit="$out/rb_inheritance_${name}_fit${suffix}.json.gz"
    run scripts/rb_inheritance_transfer.py freeze "$donor" "$dataset" results "$native" "$fit"
    expected=$(sha256sum "results/$(basename "$fit")" | cut -d' ' -f1)
    run scripts/rb_inheritance_transfer.py score "$donor" "$stage/ledgers" results "$native" "$out/rb_inheritance_${name}_scores${suffix}.json.gz" --fit "$fit" --sha256 "$expected"
  done
done
native="$out/rb_inheritance_native.json.gz"
run scripts/rb_cdk2_landmark.py "$stage/ledgers" "$native" "$out/rb_cdk2_landmark_scores.json.gz"
run scripts/rb_cdk2_state.py score "$stage/ledgers" "$native" "$out/rb_cdk2_state_scores.json.gz"
run scripts/rb_cdk2_cross_lab.py freeze "$stage/ledgers" "$out/rb_cdk2_cross_lab_frozen.json.gz"
expected=$(sha256sum results/rb_cdk2_cross_lab_frozen.json.gz | cut -d' ' -f1)
run scripts/rb_cdk2_cross_lab.py score "$cornwell" "$out/rb_cdk2_cross_lab_frozen.json.gz" results "$out/rb_cdk2_cross_lab_scores.json.gz" --sha256 "$expected"
run scripts/rb_cdk2_paired.py "$cornwell" "$out/rb_cdk2_cross_lab_frozen.json.gz" results/rb_independent_observed.json.gz "$out/rb_cdk2_paired.json.gz"
for generated in "$out"/*.json.gz; do
  cmp "$generated" "$project/results/$(basename "$generated")"
  sha256sum "$generated"
done

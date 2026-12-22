#!/bin/sh
# Rebuild molecular histories and multi-horizon division and G2 exit probabilities.
# Run from project root. Arguments: original Min Figure 1 RAR, Min enrollment ledgers,
# original Cornwell workbook 16, new scratch directory. RUNTIME_PYTHON may select a restored interpreter.
set -eu
rar=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
ledgers=$(cd "$2" && pwd)
wb=$(cd "$(dirname "$3")" && pwd)/$(basename "$3")
mkdir "$4"
stage=$(cd "$4" && pwd)
mkdir "$stage/movies" "$stage/out"
(cd "$stage/movies" && cmake -E tar xf "$rar")
py=${RUNTIME_PYTHON:-.venv/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$stage"
export PYTHONPATH="$PWD/python-tools${PYTHONPATH:+:$PYTHONPATH}"
run(){ "$py" -B scripts/run_python.py -B "$@"; }
min="$stage/min.json.gz"
cw="$stage/cornwell.json.gz"
run scripts/daughter_reporter_source.py min "$stage/movies/Figure_1/Fig1A-F" "$ledgers" "$min"
run scripts/daughter_reporter_source.py cornwell "$wb" "$cw"
out="$stage/out"
expected(){ sha256sum "results/$(basename "$1")" | cut -d' ' -f1; }
hist="$out/daughter_reporter_history_frozen.json.gz"
run scripts/daughter_reporter_history.py freeze "$min" "$cw" "$hist"
run scripts/daughter_reporter_history.py score "$min" "$cw" "$hist" results "$out/daughter_reporter_history_scores.json.gz" --sha256 "$(expected "$hist")"
fate="$out/daughter_fates_frozen.json.gz"
run scripts/daughter_fates.py freeze "$wb" "$fate"
run scripts/daughter_fates.py score "$wb" "$fate" results/rb_cdk2_comparators_model.json.gz "$out/daughter_fates_scores.json.gz" --sha256 "$(expected "$fate")"
haz="$out/daughter_competing_hazards_frozen.json.gz"
run scripts/daughter_competing_hazards.py freeze "$fate" "$haz"
run scripts/daughter_competing_hazards.py score "$wb" "$fate" "$haz" "$out/daughter_competing_hazards_scores.json.gz" --sha256 "$(expected "$haz")"
run scripts/daughter_ordered_forecast.py "$wb" "$fate" "$haz" "$out/daughter_ordered_forecast_scores.json.gz" --sha256 "$(expected "$haz")"
for file in "$out"/*.gz; do
    cmp "$file" "results/$(basename "$file")"
    sha256sum "$file"
done

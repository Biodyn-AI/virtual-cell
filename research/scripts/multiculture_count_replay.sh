#!/usr/bin/env bash
# Arguments: original McLean CSV ZIP, CTC marker ledger, new scratch directory.
set -euo pipefail
raw=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
ctc=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
mkdir "$3"
out=$(cd "$3" && pwd)
py=${SCIENTIFIC_PYTHON:-.venv/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
growth=results/hms_growth_adaptive_transfer_input.json.gz
mclean="$out/multiculture_count_mclean.json.gz"
adaptive="$out/multiculture_count_adaptive_scores.json.gz"
"$py" -B -m pytest -q -p no:cacheprovider tests/test_multiculture_count.py
"$py" -B scripts/multiculture_count_source.py "$raw" results/mcf10a_growth_dilution_audit.json "$mclean"
"$py" -B scripts/multiculture_count_model.py "$growth" "$mclean" "$out/multiculture_count_scores.json.gz"
"$py" -B scripts/multiculture_count_adaptive.py "$growth" "$mclean" "$adaptive"
"$py" -B scripts/multiculture_count_combination.py "$mclean" "$out/multiculture_count_combination_scores.json.gz"
"$py" -B scripts/multiculture_count_validation.py "$growth" "$mclean" "$ctc" "$adaptive" "$out/multiculture_count_validation_scores.json.gz"
for file in "$out"/*.json.gz; do
    cmp "$file" "results/$(basename "$file")"
    sha256sum "$file"
done
"$py" -B scripts/multiculture_count_held_predictions.py "$out" --example "$out/triple_input.json"
"$py" -B scripts/multiculture_count_predict.py "$out/triple_input.json"

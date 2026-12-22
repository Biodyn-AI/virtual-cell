#!/usr/bin/env bash
# Run from the repository root with the project's virtual environment.
set -euo pipefail
workdir=${1:-results}
raw=${2:-competition/rb-independent/raw/41586_2023_6274_MOESM16_ESM.xlsx}
mkdir -p "$workdir"
export PYTHONPATH="src:python-tools${PYTHONPATH:+:$PYTHONPATH}" TMPDIR=${TMPDIR:-/dev/shm}
python=(.venv/bin/python -B scripts/run_python.py -B)
simulate=("${python[@]}" scripts/rb_independent_native.py)
runner=("${python[@]}" scripts/rb_independent_division.py)
for variant in native tight wildtype; do
  path="$workdir/rb_independent_$variant.json.gz"
  flags=()
  if [[ $variant == tight ]]; then flags=(--tolerance 1e-9); fi
  if [[ $variant == wildtype ]]; then flags=(--wildtype); fi
  "${simulate[@]}" "$path" "${flags[@]}"
done
donors=(results/rb_lineage_fit_egf.json.gz results/rb_lineage_fit_hgf.json.gz)
observed="$workdir/rb_independent_observed.json.gz"
external="$workdir/rb_independent_external_frozen.json.gz"
score() {
  local frozen=$1 output=$2
  local hash
  hash=$(sha256sum "$frozen" | cut -d' ' -f1)
  "${runner[@]}" score "$observed" "$frozen" "$output" --sha256 "$hash"
}
"${runner[@]}" freeze "$workdir/rb_independent_native.json.gz" "${donors[@]}" "$external"
"${runner[@]}" observe "$raw" "$observed"
score "$external" "$workdir/rb_independent_external_scores.json.gz"
for variant in native tight wildtype; do
  frozen="$workdir/rb_independent_${variant}_held_frozen.json.gz"
  "${runner[@]}" freeze "$workdir/rb_independent_$variant.json.gz" "${donors[@]}" "$frozen" --observed "$observed"
  score "$frozen" "$workdir/rb_independent_${variant}_scores.json.gz"
done
for step in .1 .05; do
  frozen="$workdir/rb_independent_race${step}_frozen.json.gz"
  "${python[@]}" scripts/rb_independent_race.py "$(dirname "$raw")" "$workdir/rb_independent_native.json.gz" "$frozen" --step "$step"
  score "$frozen" "$workdir/rb_independent_race${step}_scores.json.gz"
done
biochem="$workdir/rb_independent_biochemistry_frozen.json.gz"
"${simulate[@]}" "$biochem" --hours 48
"${python[@]}" scripts/rb_independent_epitope.py "$(dirname "$raw")/41586_2023_6274_MOESM10_ESM.xlsx" "$biochem" "$workdir/rb_independent_biochemistry_scores.json.gz" --sha256 "$(sha256sum "$biochem" | cut -d' ' -f1)"
"${python[@]}" scripts/rb_independent_parental.py "$(dirname "$raw")" "$workdir/rb_independent_parental.json.gz"

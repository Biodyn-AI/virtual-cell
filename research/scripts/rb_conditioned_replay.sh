#!/usr/bin/env bash
# Run in a project checkout. A baseline-results directory can also hold the donor inputs.
set -euo pipefail
out=${1:-results}
min=${2:-competition/min-mitosis}
sbml=${3:-competition/rb-independent/flat90-pol2.xml.gz}
prior=${4:-results}
mkdir -p "$out"
export PYTHONPATH="src:python-tools${PYTHONPATH:+:$PYTHONPATH}" TMPDIR=${TMPDIR:-/dev/shm}
run=(.venv/bin/python -B scripts/run_python.py -B scripts/rb_conditioned.py)
for kind in primary controls; do
  flags=()
  stem=rb_conditioned
  if [[ $kind == controls ]]; then flags=(--controls); stem=rb_conditioned_controls; fi
  frozen="$out/${stem}_frozen.json.gz"
  "${run[@]}" freeze "$min" "$prior/rb_independent_wildtype.json.gz" "$sbml" "$frozen" "${flags[@]}"
  "${run[@]}" score "$prior/rb_cdk2_comparators_input.json.gz" "$prior/rb_independent_native.json.gz" "$frozen" "$out/${stem}_scores.json.gz" --sha256 "$(sha256sum "$frozen" | cut -d' ' -f1)"
done

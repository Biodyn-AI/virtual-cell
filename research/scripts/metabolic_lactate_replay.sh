#!/usr/bin/env bash
# Rebuild from the original assay files into a separate empty directory.
set -euo pipefail
code="$(cd "$(dirname "$0")/.." && pwd)"
archive="$1"
work="$2"
py="${PYTHON:-python3}"
mkdir -p "$work"
if [[ -n "$(ls -A "$work")" ]]; then
    echo "Replay destination must be empty to keep the numerical freeze separate" >&2
    exit 1
fi
for name in NCI60_curated.xlsx NSCLC_tableS1.xlsx NSCLC_author.xlsx; do
    ln -s "$archive/$name" "$work/$name"
done
"$py" "$code/scripts/metabolic_lactate_flux.py" register "$work" "$archive/Model.csv"
for step in external pilot score; do
    "$py" "$code/scripts/metabolic_lactate_flux.py" "$step" "$work"
done
"$py" "$code/scripts/metabolic_lactate_isotope.py" freeze "$work" --prior "$code/results/mcf10a_metabolic_multitask_tracers.json.gz"
"$py" "$code/scripts/metabolic_lactate_isotope.py" score "$work"
for step in freeze score; do
    "$py" "$code/scripts/metabolic_lactate_delta.py" "$step" "$work"
done
"$py" "$code/scripts/metabolic_lactate_repeat.py" "$work"

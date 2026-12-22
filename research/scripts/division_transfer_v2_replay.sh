#!/usr/bin/env bash
# Run from the checkout or from the portable USB bundle.
set -euo pipefail
inputs=${1:?Provide the source input folder}
outputs=${2:?Provide a separate output folder}
py=${PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$outputs"
bench=scripts/division_transfer_v2_benchmark.py
adapt=scripts/division_transfer_v2_calibration.py
base="$outputs/division_transfer_v2"
"$py" "$bench" freeze --chao "$inputs/chao-fig1.xlsx" --release "$inputs/lineage_clock_phase_donor.json.gz" --out "${base}_source.json"
for assay in FUCCI H2A; do
  workbook=Cotton_S5.xlsx
  if [ "$assay" = H2A ]; then workbook=Cotton_S8.xlsx; fi
  "$py" "$bench" forecast --freeze "${base}_source.json" --assay "$assay" --workbook "$inputs/$workbook" --out "${base}_${assay}_predictions.json.gz" --events "${base}_${assay}_events.json.gz"
done
"$py" "$adapt" intestinal --source "${base}_source.json" --annotations "$inputs/Cotton_S8.xlsx" --reference "$inputs/Cotton_S5.xlsx" --out "${base}_intestinal_pilot_predictions.json.gz" --events "${base}_intestinal_pilot_events.json.gz"
"$py" "$adapt" retinal --source "${base}_source.json" --annotations "$inputs/cellmap_tracks.csv" --confirmations "$inputs/cellmap_confirm.csv" --out "${base}_retinal_pilot_predictions.json.gz" --events "${base}_retinal_pilot_events.json.gz"
for task in FUCCI H2A intestinal_pilot retinal_pilot retinal_all; do
  "$py" "$bench" score --predictions "${base}_${task}_predictions.json.gz" --events "${base}_${task}_events.json.gz" --out "${base}_${task}_scores.json"
done

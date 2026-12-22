#!/usr/bin/env bash
# Rebuild the nomination fits, prospective scores, and retrospective stress tests from the USB bundle.
set -euo pipefail
source_dir=${1:?Provide the archived inputs folder}
out=${2:?Provide a separate output folder}
py=${PYTHON:-python3}
export OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out"
bench=scripts/organoid_nomination_benchmark.py
prefix="$out/organoid_nomination"
"$py" "$bench" train --folder "$source_dir" --out "${prefix}_fit.json"
"$py" "$bench" external --folder "$source_dir" --fit "${prefix}_fit.json" --queries "$source_dir/queries.npz" --classes "$source_dir/minipool_candidate_classes.csv" --arrays "${prefix}_minipool_predictions.npz" --out "${prefix}_minipool_seal.json"
"$py" "$bench" retrospective --folder "$source_dir" --fit "${prefix}_fit.json" --out "${prefix}_sanger_scores.json.gz"
"$py" scripts/organoid_nomination_specificity.py --folder "$source_dir" --fit "${prefix}_fit.json" --out "${prefix}_specificity.json.gz"
"$py" scripts/organoid_nomination_minipool.py --seal "${prefix}_minipool_seal.json" --arrays "${prefix}_minipool_predictions.npz" --native "$source_dir/minipool_chronos_gene_effects.csv" --repeat "$source_dir/minipool_vs_genomewide_screen_table.csv" --out "${prefix}_minipool_scores.json.gz"

#!/usr/bin/env bash
# Supply the physical USB archive, a fresh writable scratch directory, and a project checkout.
set -euo pipefail
archive=$(cd "${1:?open2026 archive}" && pwd)
mkdir -p "${2:?fresh scratch directory}"
work=$(cd "$2" && pwd)
project=$(cd "${3:?project checkout}" && pwd)
py=${PYTHON:-python}
mkdir -p "$work/upstream" "$work/prior/raw" "$work/results"
cp "$archive/upstream/rpinho.tar.gz" "$work/upstream.tar.gz"
tar xzf "$work/upstream.tar.gz" -C "$work/upstream" --strip-components=1
tar xzf "$archive/inputs/selected-cell-counts.tar.gz" -C "$work/prior"
cp "$archive"/inputs/feng-original/*Cell-Metadata.tsv.gz "$work/prior/raw/"
cp "$archive/inputs/competitive_crispri_pluripotent_frozen.json.gz" "$archive/inputs/competitive_pluripotent_split.json" "$work/results/"
cd "$project"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
# Upstream checks / rather than its output filesystem. The original run used a dedicated tmpfs.
# On a conventional filesystem the upstream default reserve can be retained.
export VCC_FLOOR_GIB=${VCC_FLOOR_GIB:-0}
"$py" -B scripts/competitive_open2026_transfer.py prep "$work" "$work/prior" "$archive/inputs/H1-train-ranges" "$work/results"
mkdir -p "$work/upstream/model_v6/out"
"$py" "$work/upstream/model_v6/pipeline.py" --arm v5b --targets "$work/targets.csv" --contexts "Feng=$work/controls.h5ad" --genes "$work/genes.csv" --banks "$work/banks" --out feng_transfer --k 275 --workers 2
"$py" -B scripts/competitive_open2026_transfer.py freeze "$work" "$work/prior" "$archive/inputs/H1-train-ranges" "$work/results"
"$py" -B scripts/competitive_open2026_score.py prepare "$work" --raw "$work/prior/raw"
"${CXX:-c++}" -O3 -std=c++17 scripts/competitive_expanded_reliability_extract.cpp -o "$work/extract"
for panel in FitnessGenes NonFitnessGenes; do
    gzip -dc "$archive/inputs/feng-original/GenomeWideScreen_${panel}_RNA-UMI-Counts.csv.gz" | "$work/extract" "$work/$panel"
done
"$py" -B scripts/competitive_open2026_score.py score "$work" --results "$work/results" --adjusted "$archive/inputs/feng_genome.npz" --old-kernel "$archive/inputs/conditioned_feng_genome.npz" --liu "$archive/inputs/competitive_arc_reference_ipsc.npz"
cmp "$work/results/competitive_open2026_scores.json.gz" "$archive/results/competitive_open2026_scores.json.gz"

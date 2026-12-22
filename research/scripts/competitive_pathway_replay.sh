#!/usr/bin/env bash
# Refit both no-donor forecasters, then reproduce the untouched outcome measurements.
set -euo pipefail
p=$(cd "$(dirname "$0")/.." && pwd)
expanded=$(cd "${1:?expanded raw directory}" && pwd)
reactome=$(cd "${2:?Reactome and H1 archive}" && pwd)
atlas=$(cd "${3:?original iPSC atlas source directory}" && pwd)
liu=$(cd "${4:?original Liu Python modules}" && pwd)
mkdir -p "${5:?fresh working directory}/results"
b=$(cd "$5" && pwd)
out="$b/results"
cd "$p"
for f in competitive_crispri_genome_frozen.json.gz competitive_expanded_split.json competitive_identity_frozen.json.gz; do cp "results/$f" "$out/"; done
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
py=${PYTHON:-python}
"$py" -B scripts/competitive_pathway.py freeze "$b" "$expanded" "$reactome" "$out"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "${LIU_PYTHON:-$py}" -B scripts/competitive_pathway_reference.py "$expanded" "$out" "$liu" "$b/reference.npz" "$out/competitive_pathway_reference_frozen.json.gz"
"$py" -B scripts/competitive_pathway.py score "$b" "$expanded" "$atlas" "$out"
"$py" -B scripts/predict_competitive_pathway.py export "$expanded" "$b" "$reactome" "$out" "$b/pathway_fit.npz"
for f in competitive_pathway_frozen.json.gz competitive_pathway_reference_frozen.json.gz competitive_pathway_scores.json.gz competitive_pathway_portable.json; do cmp "$out/$f" "results/$f"; done

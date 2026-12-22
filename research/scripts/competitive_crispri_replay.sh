#!/usr/bin/env bash
# Refit the human stem-cell RNA and direct-target models using the archived aligned measurements.
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
raw=$(cd "${1:?CRISPRi USB archive}" && pwd)
split=$(cd "${2:?Arc reference raw directory}" && pwd)
ipsc=$(cd "${3:?iPSC partitioned input directory}" && pwd)
mkdir -p "${4:?fresh working directory}"
scratch=$(cd "$4" && pwd)
out="$scratch/scores"
mkdir -p "$out"
tar xzf "$raw/genome.tar.gz" -C "$scratch"
cp "$raw"/ReactomePathways* "$scratch/"
for artifact in competitive_crispri_genome_frozen.json.gz competitive_arc_reference_scores.json.gz competitive_pluripotent_split.json; do
  cp "$project/results/$artifact" "$out/"
done
py=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
"$py" - "$scratch" <<'PY'
from pathlib import Path
import sys
import numpy as np
base = Path(sys.argv[1])
with np.load(base / 'genome/H1_held.npz') as h1:
    np.save(base / 'H1_anchor.npy', np.nan_to_num(h1['effect']))
PY
cd "$project"
for stage in freeze score; do
  "$py" -B scripts/competitive_crispri_conditioned.py "$stage" "$scratch" "$split" unused "$out" --archived-screens "$scratch/genome"
  "$py" -B scripts/competitive_crispri_own.py "$stage" "$scratch" "$split" unused "$out" --archived-screens "$scratch/genome"
  "$py" -B scripts/competitive_crispri_pluripotent.py "$stage" "$scratch" "$ipsc" unused "$out"
done
for family in conditioned own pluripotent; do
  for step in frozen scores; do
    artifact="competitive_crispri_${family}_${step}.json.gz"
    cmp "$out/$artifact" "$project/results/$artifact"
  done
done
for bank in conditioned_bank.npz conditioned_nour.npz conditioned_feng_genome.npz; do cmp "$scratch/$bank" "$raw/$bank"; done

#!/usr/bin/env bash
# Run the next H1 test split only when the validation-only gate authorizes it.
set -euo pipefail
s=${1:?output directory}; j=${2:?signed25 population package}; de=${3:?DE kernel package}
python_exec=${PYTHON:-python}
mkdir -p "$s"
raw=$j/raw; parent=$j/derived
"$python_exec" -B scripts/competitive_population_sparse.py freeze "$de/derived/train.npz" "$de/derived/frozen.npz" "$de/receipts/competitive_de_rank_frozen.json.gz" "$parent/joint-means.npz" "$j/receipts/seal.json.gz" "$s/masks.npz" "$s/seal.json.gz"
for split in validation test; do
 if [[ "$split" = test ]] && ! "$python_exec" -B -c 'import sys,gzip,json; sys.exit(json.load(gzip.open(sys.argv[1]))["selected"] is None)' "$s/decision.json.gz"; then
    echo "Validation gate retained the prior model. Final-target scoring was skipped."
    break
 fi
 "$python_exec" -B scripts/competitive_population_sparse.py null "$split" "$parent/joint-means.npz" "$j/train-ranges" "$s/$split-null.npz"
 "$python_exec" -B scripts/competitive_population_sparse_score.py audit "$split" "$parent/joint-means.npz" "$s/masks.npz" "$s/seal.json.gz" "$parent/$split-de.npz" "$s/$split-null.npz" "$j/train-ranges" "$s/$split-native.npz" "$s/$split-precision.json.gz" "$s/decision.json.gz"
 truth=$raw/validation.npz; flags=()
 if [[ "$split" = test ]]; then truth=$raw/exact-de.npz; flags=(--correction "$raw/precision.npz"); fi
 "$python_exec" -B scripts/competitive_population_sparse_score.py score "$split" "$parent/joint-means.npz" "$s/masks.npz" "$s/seal.json.gz" "$parent/$split-de.npz" "$s/$split-null.npz" "$s/$split-native.npz" "$truth" "$raw/official_${split}_means.npz" "$raw/arc_cell_eval_066.zip" "$s/decision.json.gz" "$s/$split.json.gz" "${flags[@]}"
done

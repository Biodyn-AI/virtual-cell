#!/usr/bin/env bash
# Refit neither parent. Rebuild the forecast bank and physically score each validation-qualified rule.
set -euo pipefail
family=${1:?use taper, penetrance or direction}
parent=${2:?signed25 population archive}
kernel=${3:?DE-kernel archive}
out=${4:?new output directory}
python_exec=${PYTHON:-python}
mkdir -p "$out"
if [[ "$family" == taper ]]; then
    "$python_exec" -B scripts/competitive_population_shrink30.py freeze "$parent/derived/joint-means.npz" \
        "$parent/receipts/seal.json.gz" "$kernel/derived/frozen.npz" \
        "$kernel/receipts/competitive_de_rank_frozen.json.gz" "$out/means.npz" "$out/seal.json.gz" \
        docs/competitive_population_shrink30_plan.md
elif [[ "$family" == direction ]]; then
    taper_archive=${5:?completed taper output directory}
    donor_archive=${6:?portable DE-rank archive}
    "$python_exec" -B scripts/competitive_population_shrink30_direction.py "$parent" "$taper_archive" \
        "$donor_archive" docs/competitive_population_shrink30_direction_plan.md "$out"
elif [[ "$family" == penetrance ]]; then
    "$python_exec" -B scripts/competitive_population_shrink30_penetrance.py freeze "$parent" "$out" \
        docs/competitive_population_shrink30_penetrance_plan.md
else
    exit 2
fi
for split in validation test; do
    gate=()
    if [[ "$split" == test && "$family" == direction ]]; then
        break
    fi
    if [[ "$split" == test ]]; then
        if ! "$python_exec" -c 'import gzip,json,sys; sys.exit(json.load(gzip.open(sys.argv[1]))["selected"] is None)' "$out/decision.json.gz"; then
            echo "Original model retained on validation; final data were not rescored."
            break
        fi
        gate=(--decision "$out/decision.json.gz")
    fi
    if [[ "$family" != penetrance ]]; then
        "$python_exec" -B scripts/competitive_population_shrink30.py render "$split" "$out/means.npz" \
            "$out/seal.json.gz" "$parent/train-ranges" "$out/$split-de.npz" "${gate[@]}"
        "$python_exec" -B scripts/competitive_population_precision.py "$split" "$parent/train-ranges" \
            "$out/means.npz" "$out/$split-de.npz" "$out/$split-precision.json.gz" "$out/$split-precision.npz"
    else
        "$python_exec" -B scripts/competitive_population_shrink30_penetrance.py simulate "$split" "$parent" \
            "$out" "${gate[@]}"
    fi
    "$python_exec" -B scripts/competitive_population_shrink30_score.py "$split" "$out" "$parent" \
        results "$out/$split.json.gz" "$out/decision.json.gz"
done

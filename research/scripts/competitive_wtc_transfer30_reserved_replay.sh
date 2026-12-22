#!/usr/bin/env bash
# Rebuild and compare all six held-identity prediction banks, all reference banks and measured outcomes.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: $0 /absolute/source-archive /absolute/empty-output" >&2
    exit 2
fi
archive=$1
work=$2
if [[ -e "$work" && -n "$(ls -A "$work")" ]]; then
    echo "Use an empty output directory" >&2
    exit 2
fi
mkdir -p "$work"
cd "$archive/workspace"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=${VCC_PYTHON:-python3}
for phase in reserved reserved-native; do
    dst=$work/$phase
    mkdir -p "$dst"/{pilot,cm,npc}
    "$py" scripts/competitive_wtc_transfer30_reserved.py panel "$archive/state-inputs/frozen.npz" "$dst/panel.npz" \
        --assignments "$archive/state-inputs/cm-assignments.npz" "$archive/state-inputs/npc-assignments.npz" "$archive/pilot/competitive_wtc11_assignments.npz" \
        --previous "$archive/state-inputs/cm/observed.npz" "$archive/state-inputs/npc/observed.npz" "$archive/pilot/observed.npz" "$archive/state-inputs/cm/direct.npz" "$archive/state-inputs/npc/direct.npz"
    cmp "$dst/panel.npz" "$archive/held/$phase/panel.npz"
    for state in pilot cm npc; do
        if [[ "$state" == pilot ]]; then
            raw=$archive/raw/IGVFFI7586HWIH.h5
            annotations=$archive/pilot/competitive_wtc11_assignments.npz
            native=1238
        else
            raw=$archive/state-inputs/$state.h5
            annotations=$archive/state-inputs/$state-assignments.npz
            if [[ "$state" == cm ]]; then native=2613; else native=1266; fi
        fi
        depth=53912
        plan=docs/competitive_wtc_transfer30_reserved_plan.md
        if [[ "$phase" == reserved-native ]]; then depth=$native; plan=docs/competitive_wtc_transfer30_reserved_depth_plan.md; fi
        pair=$dst/$state
        prior=$archive/held/$phase/$state
        "$py" scripts/competitive_wtc_transfer30_pooled_sampling.py freeze "$raw" "$annotations" "$dst/panel.npz" "$pair/forecasts.npz" --normalizer "$depth"
        "$py" scripts/competitive_wtc_transfer30_states_sampling.py freeze "$raw" "$annotations" "$dst/panel.npz" "$plan" "$pair/separate.npz" --normalizer "$depth"
        "$py" scripts/competitive_wtc11_score.py aggregate "$raw" "$annotations" "$pair" "$pair" --h1-normalizer "$depth"
        "$py" scripts/competitive_wtc_transfer30_pooled_sampling.py score "$pair/forecasts.npz" "$pair/observed.npz" "$pair/separate.npz" "$pair/observed.json.gz" "$plan" "$pair/scores.json.gz"
        for fname in forecasts.npz separate.npz observed.npz observed.json.gz; do cmp "$pair/$fname" "$prior/$fname"; done
        cmp "$pair/scores.json.gz" "results/competitive_wtc_transfer30_${phase}_${state}_scores.json.gz"
    done
done

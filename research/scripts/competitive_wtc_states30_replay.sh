#!/usr/bin/env bash
# Rebuild each forecast before accessing its recipient treatment outcomes.
set -euo pipefail
archive=${1:?Path to the November 30 WTC states source archive}
out=${2:?Fresh scratch directory}
p=${PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out/source" "$out/model" "$out/cm" "$out/npc"
base="$archive/source"
code=scripts/competitive_wtc_states30.py
detect=scripts/competitive_wtc_states30_detection.py
sampling=scripts/competitive_wtc_transfer30_states_sampling.py
plan=docs/competitive_wtc_states30_plan.md
"$p" "$code" freeze "$base" "$out/model" "$plan"
cmp "$out/model/seal.json.gz" results/competitive_wtc_states30_frozen.json.gz
for mode in controls treated; do
    "$p" "$detect" extract "$base/ipsc.h5" "$base/assignments.npz" "$out/model/seal.json.gz" "$mode" "$out/source/$mode.npz"
done
"$p" "$detect" train "$out/source/controls.npz" "$out/source/treated.npz" results/competitive_heterogeneity_direct_frozen.json.gz "$plan" "$out/model/direct-model.json.gz"
cmp "$out/model/direct-model.json.gz" results/competitive_wtc_states30_detection_frozen.json.gz
for state in cm npc; do
    cohort="$out/$state"
    mat=IGVFFI3549MTZZ.h5
    if [[ "$state" == npc ]]; then mat=IGVFFI9503SXXQ.h5; fi
    assignment="$archive/derived/$state-assignments.npz"
    "$p" "$sampling" freeze "$archive/raw/$mat" "$assignment" "$out/model/frozen.npz" docs/competitive_wtc_transfer30_states_sampling_plan.md "$cohort/sampling.npz"
    "$p" "$code" combine "$out/model/frozen.npz" "$out/model/seal.json.gz" "$cohort/sampling.npz" resampled "$cohort/hybrid.npz"
    "$p" "$detect" extract "$archive/raw/$mat" "$assignment" "$out/model/seal.json.gz" controls "$cohort/controls.npz"
    "$p" "$detect" infer "$cohort/controls.npz" "$out/model/direct-model.json.gz" "$cohort/direct.npz"
    cmp "$cohort/hybrid.json.gz" "$archive/$state/hybrid.json.gz"
    cmp "$cohort/direct.json.gz" "$archive/$state/direct.json.gz"
done
for state in cm npc; do
    cohort="$out/$state"
    prefix="results/competitive_wtc_states30_${state}_"
    mat=IGVFFI3549MTZZ.h5
    if [[ "$state" == npc ]]; then mat=IGVFFI9503SXXQ.h5; fi
    assignment="$archive/derived/$state-assignments.npz"
    "$p" scripts/competitive_wtc11_score.py aggregate "$archive/raw/$mat" "$assignment" "$base" "$cohort"
    "$p" "$code" evaluate "$out/model/frozen.npz" "$out/model/seal.json.gz" "$cohort/observed.npz" "$cohort/source_scores.json.gz"
    "$p" "$code" evaluate-oof "$archive/model/portable_oof.npz" "$cohort/observed.npz" "$cohort/oof_scores.json.gz"
    "$p" "$code" evaluate-hybrid "$cohort/hybrid.npz" "$cohort/observed.npz" "$cohort/hybrid_scores.json.gz"
    "$p" "$detect" extract "$archive/raw/$mat" "$assignment" "$out/model/seal.json.gz" treated "$cohort/treated.npz"
    "$p" "$detect" score "$cohort/direct.npz" "$cohort/treated.npz" "$cohort/direct_scores.json.gz"
    "$p" "$detect" audit "$cohort/direct.npz" "$cohort/treated.npz" "$out/source/controls.npz" "$out/source/treated.npz" "$cohort/direct_audit.json.gz"
    for report in observed source_scores oof_scores hybrid_scores direct_scores direct_audit; do
        cmp "$cohort/$report.json.gz" "$prefix$report.json.gz"
    done
done
printf '%s\n' 'All source and recipient replay comparisons passed.'

#!/usr/bin/env bash
# Rebuild the full comparison inside the archived Linux scientific runtime, with no network.
set -euo pipefail
archive=$(cd "${1:?study archive directory}" && pwd)
stage=${2:?fresh absolute staging directory}
[[ "$stage" = /* && ! -e "$stage" ]]
mkdir -p "$stage"
exec unshare -Urnm bash --noprofile --norc -euo pipefail -c '
    archive=$1; stage=$2
    mount --make-rprivate /
    mount -t tmpfs -o size=2400m,mode=700 tmpfs "$stage"
    for root in /data /home/ubuntu; do [[ ! -d "$root" ]] || mount -t tmpfs -o size=1m tmpfs "$root"; done
    cd "$archive"; sha256sum --quiet -c SHA256SUMS
    mkdir -p "$stage"/{runtime,tmp,home,extra,outputs}
    cp -rL workspace "$stage/project"
    tar --no-same-owner -xzf runtime/Linux-Python-environment.tar.gz -C "$stage/runtime"
    tar --no-same-owner -xzf runtime/imaging-readers.tar.gz -C "$stage/project"
    for name in h5py-crc-linux-py311 sklearn-1.9.1-linux-py311; do
        tar --no-same-owner -xzf "runtime/$name.tar.gz" -C "$stage/extra"
    done
    python3 runtime/restore-runtime.py "$stage/runtime" "$stage/project"
    ln -s "$stage/runtime/virtual-human-cell/.venv" "$stage/project/.venv"
    export TMPDIR="$stage/tmp" HOME="$stage/home" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="$stage/extra:$stage/project/scripts:$stage/project/python-tools:$stage/project/src"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    cd "$stage/project"
    p=.venv/bin/python; out="$stage/outputs"; raw="$archive/raw"
    program=scripts/competitive_wtc_recurrence30.py; adaptive=scripts/competitive_wtc_recurrence30_agreement.py
    "$p" -B "$program" prepare "$raw/stem" "$raw/cm" "$raw/npc" "$raw/frozen" \
        docs/competitive_wtc_recurrence30_plan.md "$out"
    "$p" -B "$program" freeze "$out"
    "$p" -B "$program" score "$out" "$out/scores.json.gz"
    "$p" -B "$adaptive" freeze "$out" docs/competitive_wtc_recurrence30_agreement_plan.md
    "$p" -B "$adaptive" score "$out" "$out/agreement-scores.json.gz"
    "$p" -B "$program" export "$out" "$out/parameters.npz"
    for law in constant agreement; do
        "$p" -B "$program" predict "$out/parameters.npz" cm "$archive/derived/cm-pilot.npz" \
            "$out/cm-$law.npz" --law "$law"
    done
    for f in panel forecasts agreement parameters cm-constant cm-agreement; do
        cmp "$out/$f.npz" "$archive/derived/$f.npz"
    done
    for f in panel forecasts agreement scores agreement-scores; do
        cmp "$out/$f.json.gz" "$archive/receipts/$f.json.gz"
    done
    "$p" -B -m pytest -q -p no:cacheprovider tests/test_competitive_wtc_recurrence30*.py tests/test_competitive_scorecard_recurrence30.py
    echo "Rebuilt three-state library comparisons, calibrated forecasts, assays and portable predictions."
' verify "$archive" "$stage"

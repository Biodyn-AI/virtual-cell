#!/usr/bin/env bash
# Restore the archive in a private offline namespace. Full mode also regenerates native cell statistics.
set -euo pipefail
archive=$(cd "${1:?absolute path to the USB study archive}" && pwd)
stage=${2:?fresh absolute staging path}
mode=${3:-compact}
[[ "$stage" = /* && ! -e "$stage" ]]
[[ "$mode" == compact || "$mode" == full ]]
mkdir -p "$stage"
exec unshare -Urnm bash --noprofile --norc -euo pipefail -c '
    archive=$1; stage=$2; mode=$3
    mount --make-rprivate /
    mount -t tmpfs -o size=2400m,mode=700 tmpfs "$stage"
    for place in /data /home/ubuntu; do
        [[ ! -d "$place" ]] || mount -t tmpfs -o size=1m tmpfs "$place"
    done
    cd "$archive"
    sha256sum --quiet -c SHA256SUMS
    mkdir -p "$stage"/{runtime,tmp,home,extra,outputs}
    cp -rL workspace "$stage/project"
    tar --no-same-owner -xzf runtime/Linux-Python-environment.tar.gz -C "$stage/runtime"
    tar --no-same-owner -xzf runtime/imaging-readers.tar.gz -C "$stage/project"
    for name in h5py-crc-linux-py311 sklearn-1.9.1-linux-py311; do
        tar --no-same-owner -xzf "runtime/$name.tar.gz" -C "$stage/extra"
    done
    for wheel in runtime/*.whl; do python3 -m zipfile -e "$wheel" "$stage/extra"; done
    python3 runtime/restore-runtime.py "$stage/runtime" "$stage/project"
    ln -s "$stage/runtime/virtual-human-cell/.venv" "$stage/project/.venv"
    export TMPDIR="$stage/tmp" HOME="$stage/home" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="$stage/extra:$stage/project/scripts:$stage/project/python-tools:$stage/project/src"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    cd "$stage/project"
    export PYTHON="$PWD/.venv/bin/python"
    parent="$archive/sources/parent"; kernel="$archive/sources/kernel"; donors="$archive/sources/donors"
    for family in taper penetrance direction; do
        branch="$family/"; [[ "$family" != taper ]] || branch=""
        work="$stage/outputs/$family"; mkdir -p "$work"
        if [[ "$mode" == full ]]; then
            bash scripts/competitive_population_shrink30_run.sh "$family" "$parent" "$kernel" "$work" "$stage/outputs/taper" "$donors"
        else
            for item in "$archive/derived/$branch"*.npz; do ln -s "$item" "$work/"; done
            ln -s "$archive/receipts/${branch}seal.json.gz" "$work/"
            for split in validation test; do
                [[ "$split" != test || "$family" == taper ]] || break
                "$PYTHON" -B scripts/competitive_population_shrink30_score.py "$split" "$work" "$parent" \
                    results "$work/$split.json.gz" "$work/decision.json.gz"
            done
        fi
        for item in means.npz validation-de.npz validation-precision.npz; do cmp "$work/$item" "$archive/derived/$branch$item"; done
        for item in seal.json.gz decision.json.gz validation.json.gz; do cmp "$work/$item" "$archive/receipts/$branch$item"; done
        if [[ "$family" == taper ]]; then
            cmp "$work/test.json.gz" "$archive/receipts/test.json.gz"
            cmp "$work/test-de.npz" "$archive/derived/test-de.npz"
            cmp "$work/test-precision.npz" "$archive/derived/test-precision.npz"
        fi
        if [[ "$mode" == full ]]; then
            cmp "$work/validation-precision.json.gz" "$archive/receipts/${branch}validation-precision.json.gz"
            if [[ "$family" == taper ]]; then cmp "$work/test-precision.json.gz" "$archive/receipts/test-precision.json.gz"; fi
        fi
    done
    output="$stage/outputs"; wtc="$archive/sources/wtc"; decision="$output/taper/decision.json.gz"
    "$PYTHON" -B scripts/competitive_population_shrink30_transfer.py freeze "$donors" "$wtc/frozen" \
        "$decision" docs/competitive_population_shrink30_transfer_plan.md "$output/wtc.npz" "$output/wtc-seal.json.gz"
    "$PYTHON" -B scripts/competitive_population_shrink30_transfer.py evaluate "$wtc/frozen" "$wtc/conditional.npz" \
        "$wtc/observed" "$output/wtc.npz" "$output/wtc-seal.json.gz" "$output/wtc.json.gz"
    cmp "$output/wtc.npz" "$archive/derived/wtc.npz"; cmp "$output/wtc-seal.json.gz" "$archive/receipts/wtc-seal.json.gz"
    cmp "$output/wtc.json.gz" "$archive/receipts/wtc.json.gz"
    for target in AASS LMNA; do
        n=32; [[ "$target" != AASS ]] || n=1376
        "$PYTHON" -B scripts/competitive_population_shrink30_transfer.py generate "$donors" "$parent/train-ranges" \
            "$decision" "$target" "$n" "$output/$target.npz" --gene "$target" --gene MYC --gene RB1
        cmp "$output/$target.npz" "$archive/derived/$target.npz"
    done
    "$PYTHON" -B -m pytest -q -p no:cacheprovider tests/test_competitive_population_shrink30*.py tests/test_competitive_scorecard_h130.py
    echo "Reproduced taper, responder, donor-direction and transfer scores, generated AASS and LMNA cells."
' verification "$archive" "$stage" "$mode"

#!/usr/bin/env bash
# Recreate the full H1 population experiment in an isolated archived Linux runtime.
set -euo pipefail
archive=$(cd "${1:?archive directory}" && pwd)
stage=${2:?fresh absolute staging directory}
mode=${3:-compact}
[[ "$stage" = /* && ! -e "$stage" ]]
[[ "$mode" = full || "$mode" = compact ]]
mkdir -p "$stage"
unset BASH_ENV
exec unshare -Urnm bash --noprofile --norc -euo pipefail -c '
    archive=$1; stage=$2; mode=$3
    mount --make-rprivate /
    # Optional isolated scratch mount keeps a byte-comparison-only replay off the shared tmpfs.
    if [[ "${POPULATION_EPHEMERAL_REPLAY:-0}" = 1 ]]; then mount -t tmpfs -o size=1400m,mode=700 tmpfs "$stage"; fi
    for path in /data /home/ubuntu; do [[ ! -d "$path" ]] || mount -t tmpfs -o size=1m tmpfs "$path"; done
    cd "$archive"; sha256sum --quiet -c COMPACT-SHA256SUMS
    mkdir -p "$stage"/{runtime,project,tmp,home,extra,outputs}
    cp -a workspace/. "$stage/project/"
    tar --no-same-owner -xzf runtime/Linux-Python-environment.tar.gz -C "$stage/runtime"
    tar --no-same-owner -xzf runtime/imaging-readers.tar.gz -C "$stage/project"
    for name in h5py-crc-linux-py311 sklearn-1.9.1-linux-py311; do tar --no-same-owner -xzf "runtime/$name.tar.gz" -C "$stage/extra"; done
    for w in runtime/*.whl; do python3 -m zipfile -e "$w" "$stage/extra"; done
    python3 runtime/restore-runtime.py "$stage/runtime" "$stage/project"
    ln -s "$stage/runtime/virtual-human-cell/.venv" "$stage/project/.venv"
    export TMPDIR="$stage/tmp" HOME="$stage/home" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="$stage/extra:$stage/project/scripts:$stage/project/python-tools:$stage/project/src"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 POLARS_MAX_THREADS=2 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    cd "$stage/project"
    p=.venv/bin/python; out=$stage/outputs; raw=$archive/raw
    "$p" -B scripts/competitive_population_render.py prepare "$raw" "$archive/subsets" "$raw/tail_model.npz" "$raw/quantitative.npz" "$out/means.npz" "$out/seal.json.gz"
    cmp "$out/means.npz" "$archive/derived/means.npz"; cmp "$out/seal.json.gz" "$archive/receipts/seal.json.gz"
    if [[ "$mode" = full ]]; then (cd "$archive" && sha256sum --quiet -c SHA256SUMS); fi
    for split in validation test; do
        selection=(); flags=(); callflags=(); gold="$raw/validation.npz"
        if [[ "$split" = test ]]; then
            selection=(--selection "$out/selection.json.gz"); gold="$raw/exact-de.npz"; callflags=(--correction "$raw/precision.npz")
            flags=(--correction "$raw/precision.npz" --luan-des "$raw/competitive_luan_des.json.gz" --luan-bulk "$raw/competitive_luan_scores.json.gz")
        fi
        de="$archive/derived/$split-de.npz"
        if [[ "$mode" = full ]]; then
            "$p" -B scripts/competitive_population_render.py simulate "$out/means.npz" "$out/seal.json.gz" "$split" "$archive/train-ranges" "$out/$split-de.npz" "${selection[@]}"
            cmp "$out/$split-de.npz" "$de"
            "$p" -B scripts/competitive_population_precision.py "$split" "$archive/train-ranges" "$out/means.npz" "$de" "$out/$split-precision.json.gz" "$out/$split-precision.npz"
            cmp "$out/$split-precision.json.gz" "$archive/receipts/$split-precision.json.gz"
            cmp "$out/$split-precision.npz" "$archive/derived/$split-precision.npz"
        fi
        "$p" -B scripts/competitive_population_score.py "$split" "$out/means.npz" "$de" "$gold" "$raw/official_${split}_means.npz" "$raw/arc_cell_eval_066.zip" "$out/$split.json.gz" "$out/selection.json.gz" "${flags[@]}" --predicted-precision "$archive/derived/$split-precision.npz"
        cmp "$out/$split.json.gz" "$archive/receipts/$split.json.gz"
        "$p" -B scripts/competitive_population_calls.py "$de" "$gold" "$out/$split-calls.json.gz" "${callflags[@]}" --predicted-precision "$archive/derived/$split-precision.npz"
        cmp "$out/$split-calls.json.gz" "$archive/receipts/$split-calls.json.gz"
    done
    cmp "$out/selection.json.gz" "$archive/receipts/selection.json.gz"
    "$p" -B -m pytest -q -p no:cacheprovider tests/test_competitive_population.py
' verify "$archive" "$stage" "$mode"

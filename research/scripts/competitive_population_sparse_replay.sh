#!/usr/bin/env bash
# Recheck the TRAIN-derived response prevalence correction and its validation gate in an isolated archived Linux runtime.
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
    j="$archive/compound"; d="$archive/kernel"; raw="$j/raw"; parent="$j/derived"
    if [[ "$mode" = full ]]; then
        (cd "$archive" && sha256sum --quiet -c SHA256SUMS)
        PYTHON="$p" bash scripts/competitive_population_sparse_run.sh "$out" "$j" "$d"
    else
        "$p" -B scripts/competitive_population_sparse.py freeze "$d/derived/train.npz" "$d/derived/frozen.npz" "$d/receipts/competitive_de_rank_frozen.json.gz" "$parent/joint-means.npz" "$j/receipts/seal.json.gz" "$out/masks.npz" "$out/seal.json.gz"
        for split in validation test; do
            if [[ "$split" = test ]] && ! "$p" -B -c "import sys,gzip,json;sys.exit(json.load(gzip.open(sys.argv[1]))[\"selected\"] is None)" "$out/decision.json.gz"; then break; fi
            truth="$raw/validation.npz"; flags=()
            if [[ "$split" = test ]]; then truth="$raw/exact-de.npz"; flags=(--correction "$raw/precision.npz"); fi
            "$p" -B scripts/competitive_population_sparse_score.py score "$split" "$parent/joint-means.npz" "$out/masks.npz" "$out/seal.json.gz" "$parent/$split-de.npz" "$archive/derived/$split-null.npz" "$archive/derived/$split-native.npz" "$truth" "$raw/official_${split}_means.npz" "$raw/arc_cell_eval_066.zip" "$out/decision.json.gz" "$out/$split.json.gz" "${flags[@]}"
        done
    fi
    for f in "$out"/*; do
        base=$(basename "$f")
        if [[ "$base" = *.npz ]]; then original="$archive/derived/$base"; else original="$archive/receipts/$base"; fi
        cmp "$f" "$original"
    done
    "$p" -B -m pytest -q -p no:cacheprovider tests/test_competitive_population_sparse.py
' verify "$archive" "$stage" "$mode"

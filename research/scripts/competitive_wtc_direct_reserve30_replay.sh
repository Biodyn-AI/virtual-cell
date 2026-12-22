#!/usr/bin/env bash
# Restore a self-contained source archive and regenerate both sequentially sealed evaluations.
set -euo pipefail
archive=$(cd "${1:?study archive}" && pwd)
stage=${2:?fresh absolute staging directory}
[[ "$stage" = /* && ! -e "$stage" ]]
mkdir -p "$stage"
exec unshare -Urnm bash --noprofile --norc -euo pipefail -c '
    archive=$1; stage=$2
    mount --make-rprivate /
    mount -t tmpfs -o size=2000m,mode=700 tmpfs "$stage"
    for place in /data /home/ubuntu; do [[ ! -d "$place" ]] || mount -t tmpfs -o size=1m tmpfs "$place"; done
    cd "$archive"; sha256sum --quiet -c SHA256SUMS
    mkdir -p "$stage"/{runtime,tmp,home,extra,output}
    cp -rL workspace "$stage/project"
    tar --no-same-owner -xzf runtime/Linux-Python-environment.tar.gz -C "$stage/runtime"
    tar --no-same-owner -xzf runtime/imaging-readers.tar.gz -C "$stage/project"
    for name in h5py-crc-linux-py311 sklearn-1.9.1-linux-py311; do tar --no-same-owner -xzf "runtime/$name.tar.gz" -C "$stage/extra"; done
    python3 runtime/restore-runtime.py "$stage/runtime" "$stage/project"
    ln -s "$stage/runtime/virtual-human-cell/.venv" "$stage/project/.venv"
    export TMPDIR="$stage/tmp" HOME="$stage/home" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="$stage/extra:$stage/project/scripts:$stage/project/python-tools:$stage/project/src"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    cd "$stage/project"; p=.venv/bin/python; source="$archive/raw"; output="$stage/output"; derived="$archive/derived"
    program=scripts/competitive_wtc_direct_reserve30.py
    mapped=scripts/competitive_wtc_direct_reserve30_alias.py
    detector=scripts/competitive_wtc_states30_detection.py
    parent="$source/prior-model.json.gz"
    "$p" -B "$program" roster "$source/catalogue.json.gz" "$parent" "$output/roster.json.gz"
    for mode in primary alias; do
        out=$output; ref=$derived; gate="$archive/receipts/preoutcome.json"
        if [[ "$mode" == alias ]]; then
            out="$output/alias"; ref="$derived/alias"; gate="$archive/receipts/alias-preoutcome.json"
            mkdir -p "$out"
            cp -rL "$archive/identifiers" "$out/identifiers"
            cp docs/competitive_wtc_direct_reserve30_alias_plan.md "$out/plan.md"
        fi
        for k in stem cm npc; do
            mkdir -p "$out/$k"; ass="$source/$k/assignments.npz"; mat="$source/$k/matrix.h5"
            if [[ "$mode" == alias ]]; then
                "$p" -B "$mapped" prepare "$ass" "$mat" "$k" "$out"
                ass="$out/$k/assignments.npz"
                cmp "$out/$k/mapping.json.gz" "$ref/$k/mapping.json.gz"
            fi
            "$p" -B "$detector" extract "$mat" "$ass" "$out/roster.json.gz" controls "$out/$k/controls.npz"
            cmp "$out/$k/controls.npz" "$ref/$k/controls.npz"
            if [[ "$k" == stem ]]; then
                "$p" -B "$detector" extract "$mat" "$ass" "$out/roster.json.gz" treated "$out/$k/treated.npz"
                cmp "$out/$k/treated.npz" "$ref/$k/treated.npz"
            fi
        done
        if [[ "$mode" == primary ]]; then
            "$p" -B "$program" expand "$parent" "$source/previous/stem" "$source/previous" "$out" docs/competitive_wtc_direct_reserve30_plan.md docs/competitive_wtc_direct_reserve30_zero_control.md
        else
            "$p" -B "$mapped" extend "$output/expanded.json.gz" "$out"
        fi
        "$p" -B "$program" freeze "$out"
        for key in expanded frozen roster; do cmp "$out/$key.json.gz" "$ref/$key.json.gz"; done
        for k in cm npc; do cmp "$out/$k/forecast.npz" "$ref/$k/forecast.npz"; done
        for k in cm npc; do
            ass="$source/$k/assignments.npz"; name=scores
            if [[ "$mode" == alias ]]; then ass="$out/$k/assignments.npz"; name=case; fi
            "$p" -B "$detector" extract "$source/$k/matrix.h5" "$ass" "$out/roster.json.gz" treated "$out/$k/treated.npz"
            "$p" -B "$program" score "$out" "$gate" "$k" "$out/$k/$name.json.gz"
            cmp "$out/$k/treated.npz" "$ref/$k/treated.npz"; cmp "$out/$k/$name.json.gz" "$ref/$k/$name.json.gz"
        done
    done
    "$p" -B "$program" compatibility "$parent" "$output/alias/expanded.json.gz" "$source/previous/stem" "$source/previous" "$output/compatibility.json.gz"
    cmp "$output/compatibility.json.gz" "$derived/compatibility.json.gz"
    "$p" -B "$detector" forecast "$output/alias/expanded.json.gz" --target BCL6 --histogram 300 100 30 20 --state cm > "$output/BCL6-example.json"
    "$p" -B "$detector" forecast "$output/alias/expanded.json.gz" --target NGFRAP1 --histogram 300 100 30 20 --state npc > "$output/BEX3-example.json"
    cmp "$output/BCL6-example.json" "$derived/BCL6-example.json"
    cmp "$output/BEX3-example.json" "$derived/alias/BEX3-example.json"
    "$p" -B -m pytest -q -p no:cacheprovider tests/test_competitive_wtc_direct_reserve30.py tests/test_competitive_scorecard_direct_reserve30.py
    echo "Rebuilt the two recipient direct-response studies and the separately sealed BEX3 case from raw cells."
' verification "$archive" "$stage"

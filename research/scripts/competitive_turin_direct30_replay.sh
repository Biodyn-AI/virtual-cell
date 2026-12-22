#!/usr/bin/env bash
# Reconstruct the matched SCR forecasts and two Turin detections with archived Linux R and Python.
set -euo pipefail
archive=$(cd "${1:?archive}" && pwd)
scratch=${2:?fresh absolute path}
[[ "$scratch" = /* && ! -e "$scratch" ]]
mkdir -p "$scratch"
exec unshare -Urnm bash -euc '
    a=$1; s=$2
    mount --make-rprivate /
    mount -t tmpfs -o size=2g,exec tmpfs "$s"
    for d in /data /home/ubuntu; do [[ ! -d "$d" ]] || mount -t tmpfs -o size=1m tmpfs "$d"; done
    cd "$a"; sha256sum --quiet -c REPLAY_SHA256SUMS
    mkdir -p "$s"/{renv,runtime,project,extra,tmp,home,results}
    tar -xzf "$a/runtime/turin-r-linux.tar.gz" --no-same-owner -C "$s/renv"
    tar -xzf "$a/runtime/Linux-Python-environment.tar.gz" --no-same-owner -C "$s/runtime"
    cp -a "$a/workspace/." "$s/project/"
    tar -xzf "$a/runtime/imaging-readers.tar.gz" --no-same-owner -C "$s/project"
    for pkg in h5py-crc-linux-py311 sklearn-1.9.1-linux-py311; do tar -xzf "$a/runtime/$pkg.tar.gz" --no-same-owner -C "$s/extra"; done
    python3 "$a/runtime/restore-runtime.py" "$s/runtime" "$s/project"
    ln -s "$s/runtime/virtual-human-cell/.venv" "$s/project/.venv"
    cd "$s/project"
    export HOME="$s/home" TMPDIR="$s/tmp" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    export PYTHONPATH="$s/extra:$s/project/scripts:$s/project/python-tools:$s/project/src"
    d="$s/renv"; export R_HOME="$d/usr/lib/R" R_LIBS="$d/usr/lib/R/site-library"
    export R_SHARE_DIR="$d/usr/share/R/share" R_DOC_DIR="$d/usr/share/R/doc" R_INCLUDE_DIR="$d/usr/share/R/include"
    export LD_LIBRARY_PATH="$d/usr/lib/R/lib:$d/usr/lib/x86_64-linux-gnu:$d/usr/lib/x86_64-linux-gnu/blas:$d/usr/lib/x86_64-linux-gnu/lapack"
    rr="$R_HOME/bin/exec/R"; py=.venv/bin/python; r=scripts/competitive_turin_direct30_counts.R; runner=scripts/competitive_turin_direct30.py
    "$rr" --vanilla --slave -f tests/competitive_turin_direct30_fixture.R
    "$rr" --vanilla --slave -f "$r" --args controls "$a/raw/turin.rds" "$s/controls.tsv"
    cmp "$s/controls.tsv" "$a/derived/controls.tsv"
    cp results/competitive_wtc_states30_detection_frozen.json.gz "$s/results/"
    "$py" -B "$runner" freeze "$s/controls.tsv" "$a/source" "$s/results"
    cmp "$s/results/competitive_turin_direct30_frozen.json.gz" "$a/receipts/competitive_turin_direct30_frozen.json.gz"
    "$rr" --vanilla --slave -f "$r" --args treated "$a/raw/turin.rds" "$s/treated.tsv"
    cmp "$s/treated.tsv" "$a/derived/treated.tsv"
    "$rr" --vanilla --slave -f scripts/competitive_turin_direct30_qa.R --args "$a/raw/turin.rds" "$a/raw/cell_info.txt" "$s/controls.tsv" "$s/treated.tsv"
    "$py" -B "$runner" score "$s/treated.tsv" "$s/controls.tsv" "$s/results"
    cmp "$s/results/competitive_turin_direct30_scores.json.gz" "$a/receipts/competitive_turin_direct30_scores.json.gz"
    cp "$s/results"/competitive_turin_direct30_*.json.gz results/
    "$py" -B -m pytest -q -p no:cacheprovider tests/test_competitive_turin_direct30.py tests/test_competitive_scorecard_turin_direct30.py
' replay "$archive" "$scratch"

#!/usr/bin/env bash
set -euo pipefail
package=$(realpath "${1:?supply pretrained DE archive}")
external=$(realpath "${2:?supply independent Keshet data and comparator directory}")
out=$(realpath -m "${3:?supply a new path}")
[[ ! -e "$out" ]] || { echo 'Output directory already exists' >&2; exit 2; }
export PYTHONPATH="$PWD/scripts:$PWD/src:$PWD/python-tools:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${VHC_PYTHON:-.venv/bin/python}
"$py" -B scripts/competitive_de_rank_keshet.py freeze "$package" "$package/raw" "$package/subsets" "$out"
"$py" -B scripts/competitive_de_rank_keshet.py score "$out" "$external" "$external/competitive_arc_reference_external_tail.json.gz" "$external/tail.npz" "$external/quantitative.npz" "$external/keshet_frozen.npz" "$out/competitive_de_rank_keshet.json.gz"
cmp "$out/competitive_de_rank_keshet.json.gz" results/competitive_de_rank_keshet.json.gz
sha256sum "$out/competitive_de_rank_keshet.json.gz"

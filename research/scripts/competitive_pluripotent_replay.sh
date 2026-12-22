#!/usr/bin/env bash
set -euo pipefail
raw=$(realpath "${1:?Supply original Nourreddine and Feng source files}")
donors=$(realpath "${2:?Supply the five prior donor NPZs and H1-control-genes.csv.gz}")
out=${3:?Supply a fresh replay directory}
mkdir -p "$out"
out=$(realpath "$out")
[[ -z "$(ls -A "$out")" ]] || { echo 'Replay output must be empty' >&2; exit 2; }
work="$out/work"
mkdir -p "$work/tmp" "$work/observation"
export TMPDIR="$work/tmp" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src:$PWD/python-tools:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
run(){ "${RUNTIME_PYTHON:-.venv/bin/python}" -B scripts/run_python.py -B "$@"; }
axes=results/competitive_crispri_genome_frozen.json.gz
split="$out/competitive_pluripotent_split.json"
frozen="$out/competitive_pluripotent_frozen.json.gz"
selected="$out/competitive_pluripotent_selected.json.gz"
observer="$out/competitive_pluripotent_observation_frozen.json.gz"
run scripts/competitive_pluripotent_partition.py register "$axes" "$split"
for site in nour feng_genome feng_targeted; do
    run scripts/competitive_pluripotent_inputs.py "$raw" "$axes" "$work/$site.npz" "$site"
    run scripts/competitive_pluripotent_partition.py split "$work/$site.npz" "$split" "$work/subsets" "$site"
done
run scripts/competitive_pluripotent.py freeze "$donors" "$axes" "$work/source_bank.npz" "$frozen"
run scripts/competitive_pluripotent_observation.py freeze "$work/source_bank.npz" "$donors/H1-control-genes.csv.gz" "$split" "$work/observer.npz" "$observer"
run scripts/competitive_pluripotent.py select "$work/source_bank.npz" "$frozen" "$work/subsets/development/nour.npz" "$out/competitive_pluripotent_nour_development.json.gz" --selection "$selected"
for site in nour feng_genome feng_targeted; do
    for group in development validation test; do
        target="$work/subsets/$group/$site.npz"
        if [[ "$site/$group" != nour/development ]]; then
            run scripts/competitive_pluripotent.py test "$work/source_bank.npz" "$frozen" "$target" "$out/competitive_pluripotent_${site}_${group}.json.gz" --selection "$selected"
        fi
        run scripts/competitive_pluripotent_observation.py score "$work/source_bank.npz" "$frozen" "$work/observer.npz" "$observer" "$target" "$work/observation/${site}_${group}.json.gz" "${site%%_*}"
    done
done
run - "$work/observation" "$out/competitive_pluripotent_observation_scores.json.gz" <<'PY'
from pathlib import Path
import sys
from competitive_crispri import dump,load
folder=Path(sys.argv[1])
dump(Path(sys.argv[2]),{p.name.split('.')[0]:load(p) for p in sorted(folder.glob('*.json.gz'))})
PY
for artifact in "$out"/competitive_pluripotent*; do
    cmp "$artifact" "results/$(basename "$artifact")"
    sha256sum "$artifact"
done

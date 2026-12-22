#!/usr/bin/env bash
set -euo pipefail
raw=$(cd "${1:?provide archived raw directory}" && pwd)
mkdir -p "${2:?provide a fresh output directory}"
out=$(cd "$2" && pwd)
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
export PYTHONPATH="$repo/scripts:$repo/src:$repo/python-tools:${PYTHONPATH:-}"
py=${VHC_PYTHON:-"$repo/.venv/bin/python"}
run() { "$py" -B scripts/run_python.py -B "$@"; }
prof="$out/competitive_arc_reference_profiles.npz"
seal="$out/competitive_arc_reference_frozen.json.gz"
run scripts/competitive_arc_reference.py freeze "$raw" "$prof" "$seal"
run scripts/competitive_arc_reference.py score "$raw" "$prof" "$seal" "$out/competitive_arc_reference_scores.json.gz"
run scripts/competitive_arc_reference.py compact "$raw" "$prof" "$seal" "$out/competitive_arc_reference_test100.npz"
run scripts/competitive_arc_reference_portal.py "$raw/arc-2025-archive.html" "$out/competitive_arc_reference_podium.json"
run scripts/competitive_arc_reference_ipsc.py "$raw" "$raw/ipsc_development" "$raw/ipsc_split.json"     "$out/competitive_arc_reference_ipsc.npz" "$out/competitive_arc_reference_ipsc_frozen.json.gz"
means="$raw/official_test_means.npz"
if [[ -n "${3:-}" ]]; then
    run scripts/competitive_arc_reference_pds.py aggregate "$3" "$out/official_test_means.npz"
    cmp "$means" "$out/official_test_means.npz"
fi
run scripts/competitive_arc_reference_pds.py score "$raw" "$means" "$raw/conditioned_bank.npz"     "$out/competitive_arc_reference_test100.npz" "$out/competitive_arc_reference_pds.json.gz"
for suffix in frozen.json.gz scores.json.gz test100.npz podium.json ipsc_frozen.json.gz pds.json.gz; do
    file="competitive_arc_reference_$suffix"
    cmp "$repo/results/$file" "$out/$file"
done

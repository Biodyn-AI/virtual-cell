#!/usr/bin/env bash
set -euo pipefail
raw=$(cd "${1:?Provide archived raw inputs}" && pwd)
subsets=$(cd "${2:?Provide six external donor partitions}" && pwd)
cells=$(cd "${3:?Provide the exported external cell means}" && pwd)
mkdir -p "${4:?Provide a fresh output directory}"
out=$(cd "$4" && pwd)
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
export PYTHONPATH="$repo/scripts:$repo/src:$repo/python-tools:${PYTHONPATH:-}"
py=${VHC_PYTHON:-"$repo/.venv/bin/python"}
run() { "$py" -B scripts/run_python.py -B "scripts/competitive_arc_reference_$1.py" "${@:2}"; }
train="$raw/official_train_means.npz"
val="$raw/official_validation_means.npz"
test="$raw/official_test_means.npz"
selection="$out/competitive_arc_reference_kolf_selection.json.gz"
first="$out/competitive_arc_reference_kolf_scores.json.gz"
quant="$out/competitive_arc_reference_quantitative_frozen.json.gz"
final="$out/competitive_arc_reference_tail_frozen.json.gz"
run kolf fit "$raw" "$subsets" "$train" "$val" "$out/kolf.npz" "$selection" --external "$out/keshet_frozen.npz"
run kolf score "$raw" "$test" "$out/kolf.npz" "$selection" results/competitive_arc_reference_pds.json.gz "$first"
run quantitative fit "$raw" "$subsets" "$train" "$out/quantitative.npz" "$quant"
run quantitative score "$val" "$test" "$out/quantitative.npz" "$quant" "$out/competitive_arc_reference_quantitative_scores.json.gz"
run tail fit "$raw" "$subsets" "$train" "$val" "$out/tail.npz" "$final"
run tail score "$raw" "$train" "$test" "$out/tail.npz" "$final" results/competitive_luan_scores.json.gz "$first" "$out/competitive_arc_reference_tail_scores.json.gz"
run predict export "$raw" "$subsets" "$train" "$final" "$out/tail.npz" "$out/tail_model.npz" "$out/tail_render.npz"
run external authors "$out/keshet_frozen.npz" "$out/competitive_arc_reference_external_authors.json.gz" "$raw/Keshet-mmc6.xlsx" "$raw/Keshet-mmc11.xlsx"
run external_cells "$cells" "$out/keshet_frozen.npz" "$out/quantitative.npz" "$out/competitive_arc_reference_external_cells.json.gz"
run external_cells "$cells" "$out/keshet_frozen.npz" "$out/quantitative.npz" "$out/competitive_arc_reference_external_tail.json.gz" --tail "$out/tail.npz"
for name in kolf_selection kolf_scores quantitative_frozen quantitative_scores tail_frozen tail_scores external_authors external_cells external_tail; do
    file="competitive_arc_reference_$name.json.gz"
    cmp "$repo/results/$file" "$out/$file"
done

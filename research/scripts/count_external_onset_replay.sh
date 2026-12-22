#!/usr/bin/env bash
set -euo pipefail
raw=${1:?Supply original count files}
out=${2:?Supply fresh output folder}
mkdir -p "$out"
run(){ "${RUNTIME_PYTHON:-.venv/bin/python}" -B scripts/run_python.py -B "$@"; }
for module in count_external_onset count_external_onset_breast count_external_onset_cisplatin; do
    f="$out/${module}_frozen.json.gz"
    s="$out/${module}_scores.json.gz"
    if [[ "$module" == count_external_onset_breast ]]; then
        run scripts/"$module".py freeze "$raw" "$out/count_external_onset_scores.json.gz" "$f"
        cmp "$f" "results/$(basename "$f")"
        run scripts/"$module".py score "$raw" "$f" "$s"
    else
        run scripts/"$module".py freeze "$raw" "$f"
        cmp "$f" "results/$(basename "$f")"
        run scripts/"$module".py score "$raw" "$s" --frozen "$f"
    fi
    cmp "$s" "results/$(basename "$s")"
    sha256sum "$f" "$s"
done
run scripts/count_external_onset_predict.py 100 110 115 108 --peer-log2-change -0.4 --neighbor-log2-change -0.35

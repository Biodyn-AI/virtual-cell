#!/usr/bin/env bash
# Rebuild current forecasts from the archived studies and compare every byte
# with the release. The scratch directory must start empty.
set -euo pipefail
cd "$(dirname "$0")/.."
raw=${1:?Supply the directory containing the RNA GEO inputs}
barjoseph=${2:?Supply the Bar-Joseph input directory}
scratch=${3:?Supply an empty scratch directory}
mkdir -p "$scratch"
if test -n "$(ls -A "$scratch")"; then
    echo 'Choose an empty scratch directory.' >&2
    exit 2
fi
run() { .venv/bin/python -B scripts/run_python.py -B "scripts/$1.py" "${@:2}"; }
compare() { cmp "$scratch/$1" "results/$1"; echo "Matched $1"; }
# Use the originally registered seal as the scorer's expected hash.
seal() { sha256sum "results/$1" | cut -d' ' -f1; }

donor=reentry_expression_frozen.json.gz
run reentry_expression fit "$raw" results "$scratch/$donor"
compare "$donor"
roster=reentry_expression_identities.json.gz
rescued=reentry_resolved_gene_scores.json.gz
run reentry_identities "$scratch/$donor" "$raw/hgnc.tsv" "$scratch/$roster"
compare "$roster"
run score_reentry_resolved_genes "$raw" "$scratch/$donor" "$scratch/$roster" "$scratch/$rescued"
compare "$rescued"
for study in Chang Waters; do
    prefix="reentry_expr_${study}_early.json.gz"
    scores="reentry_expr_${study}_scores.json.gz"
    run score_reentry_expression freeze "$raw" "$scratch/$donor" "$scratch/$prefix" --study "$study"
    compare "$prefix"
    run score_reentry_expression score "$raw" "$scratch/$donor" "$scratch/$scores" --lock "$scratch/$prefix" --expected "$(seal "$prefix")"
    compare "$scores"
done
for pair in 'reentry_expression_protein reentry_protein' 'reentry_context reentry_context' 'reentry_wi38 reentry_wi38_clock_corrected' 'reentry_second_day reentry_second_day'; do
    read -r script prefix <<< "$pair"
    frozen="${prefix}_frozen.json.gz"
    scores="${prefix}_scores.json.gz"
    run "$script" freeze "$raw" "$scratch/$donor" "$scratch/$frozen"
    compare "$frozen"
    run "$script" score "$raw" "$scratch/$frozen" "$scratch/$scores" --expected "$(seal "$frozen")"
    compare "$scores"
done
frozen=reentry_bj_frozen.json.gz
scores=reentry_bj_scores.json.gz
run reentry_bj_transfer freeze "$barjoseph" "$raw" "$scratch/$frozen"
compare "$frozen"
run reentry_bj_transfer score "$barjoseph" "$raw" "$scratch/$scores" --lock "$scratch/$frozen" --expected "$(seal "$frozen")"
compare "$scores"

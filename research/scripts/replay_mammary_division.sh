#!/bin/sh
# Rebuild the native-signal and family-clock benchmarks and compare their exact saved bytes.
set -eu
if [ "$#" -ne 4 ]; then
    echo "Usage: $0 rb-source-folder Clemson-XML-folder empty-output-folder scientific-python" >&2
    exit 2
fi
source_dir=$(cd "$1" && pwd)
clemson_dir=$(cd "$2" && pwd)
mkdir -p "$3"
out=$(cd "$3" && pwd)
python=$4
cd "$(dirname "$0")/.."
if [ -n "$(ls -A "$out")" ]; then
    echo "The replay needs an empty output directory" >&2
    exit 2
fi
run() { "$python" -B scripts/run_python.py -B "$@"; }
digest() { "$python" -B -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"; }
# The native ODE solve can take several minutes. The archived XML must be
# present under the relative data/sparced path in the project for this option.
for spec in 'native 1e-8' 'native_tight 1e-9'; do
    set -- $spec
    file="rb_lineage_$1.json.gz"
    if [ "${RECOMPUTE_NATIVE:-0}" = 1 ]; then
        run scripts/rb_lineage_native.py "$out/$file" --rtol "$2"
        cmp "results/$file" "$out/$file"
    else
        cp "results/$file" "$out/$file"
    fi
done
for suffix in '' '_tight'; do
    signals="$out/rb_lineage_native$suffix.json.gz"
    for arm in egf hgf; do
        upper=$(echo "$arm" | tr '[:lower:]' '[:upper:]')
        run scripts/rb_lineage_division.py "$source_dir/lineages" "$signals" "$out/rb_lineage_fit_$arm$suffix.json.gz" --training-only "$upper"
    done
    run scripts/rb_lineage_division.py "$source_dir/lineages" "$signals" "$out/rb_lineage_scores$suffix.json.gz" \
        --fit-egf "$out/rb_lineage_fit_egf$suffix.json.gz" --fit-hgf "$out/rb_lineage_fit_hgf$suffix.json.gz"
done
run scripts/rb_sister_transfer.py freeze "$source_dir/lineages" "$source_dir/MDD_RPPA_Level4.csv" "$out/rb_sister_frozen.json.gz"
run scripts/rb_sister_transfer.py score "$source_dir/lineages" "$out/rb_sister_frozen.json.gz" "$out/rb_sister_scores.json.gz" --sha256 "$(digest results/rb_sister_frozen.json.gz)"
run scripts/sister_clock_transfer.py freeze "$source_dir/lineages" "$clemson_dir" results "$out/sister_clock_donors.json.gz"
run scripts/sister_clock_transfer.py score "$clemson_dir" results "$out/sister_clock_donors.json.gz" "$out/sister_clock_clemson.json.gz" --sha256 "$(digest results/sister_clock_donors.json.gz)"
run scripts/sister_clock_times.py "$source_dir/early-clocks" "$source_dir/late-clocks" "$out/sister_clock_times.json.gz"
run scripts/rb_lineage_audit.py "$out" "$out/rb_lineage_audit.json.gz"
for path in "$out"/*.json.gz; do
    cmp "$path" "results/$(basename "$path")"
done
echo "All 14 saved signal, family, clock and audit files match. Recomputed native = ${RECOMPUTE_NATIVE:-0}."

#!/usr/bin/env bash
# Rebuild each frozen development bank and subsequently score unopened study blocks.
set -euo pipefail
if (( $# < 2 || $# > 3 )); then
  echo "Usage: competitive_counts_replay.sh RAW_DIR OUTPUT_DIR [SKLEARN_TARBALL]" >&2
  exit 2
fi
repo=$(cd "$(dirname "$0")/.." && pwd)
raw=$(cd "$1" && pwd)
mkdir -p "$2"
out=$(cd "$2" && pwd)
sk_archive=${3:-"$raw/../deps/sklearn-1.9.1-linux-py311.tar.gz"}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
if [[ -f "$sk_archive" ]]; then
  (cd "$(dirname "$sk_archive")" && echo "691e095c1bbff75e9f17c90817e74f3e9d69795514b14e610437cd01ecee3dbb  $(basename "$sk_archive")" | sha256sum -c -)
  tar --no-same-owner -xzf "$sk_archive" -C "$scratch"
fi
cd "$repo"
export PYTHONPATH="$scratch:$repo/src:$repo/python-tools:$repo/scripts:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
py=${VHC_PYTHON:-"$repo/.venv/bin/python"}
run() { "$py" -B scripts/run_python.py -B "$@"; }
run scripts/competitive_counts.py "$raw" "$out/competitive_counts_frozen.json.gz" "$out/competitive_counts_cv.json.gz"
run scripts/competitive_counts_score.py "$raw" "$out/competitive_counts_frozen.json.gz" results/count_live_transfer_bank.json.gz "$out/competitive_counts_external.json.gz"
run scripts/competitive_counts_washout.py freeze "$raw" "$out/competitive_counts_postchange_frozen.json.gz"
run scripts/competitive_counts_washout.py evaluate "$raw" "$out/competitive_counts_postchange_frozen.json.gz" "$out/competitive_counts_postchange_scores.json.gz"
run scripts/competitive_counts_challengers.py freeze "$raw" "$out/competitive_counts_challengers_frozen.json.gz"
run scripts/competitive_counts_challengers.py score "$out/competitive_counts_challengers_frozen.json.gz" "$out/competitive_counts_postchange_scores.json.gz" "$out/competitive_counts_challengers_scores.json.gz"
run scripts/competitive_counts_sparse.py "$raw" "$out/competitive_counts_postchange_frozen.json.gz" "$out/competitive_counts_challengers_frozen.json.gz" "$out/competitive_counts_sparse.json.gz"
run scripts/competitive_counts_capacity.py score "$raw" "$out/competitive_counts_postchange_frozen.json.gz" "$out/competitive_counts_challengers_frozen.json.gz" "$out/competitive_counts_capacity.json.gz"
run scripts/competitive_counts_warsaw.py "$raw" "$out/competitive_counts_postchange_frozen.json.gz" "$out/competitive_counts_challengers_frozen.json.gz" "$out/competitive_counts_warsaw.json.gz"
run scripts/competitive_counts_transfer_audit.py "$raw" "$out/competitive_counts_frozen.json.gz" "$out/competitive_counts_postchange_scores.json.gz" "$out/competitive_counts_warsaw.json.gz" "$out/competitive_counts_transfer_audit.json.gz"
for f in "$repo"/results/competitive_counts_*.json.gz; do
  cmp "$f" "$out/$(basename "$f")"
done

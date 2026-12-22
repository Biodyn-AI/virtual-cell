#!/usr/bin/env bash
# From a repository checkout, pass the output and source workbook folders.
set -euo pipefail
out=${1:-results}
raw=${2:-competition/phase-exit-challenge/raw}
mkdir -p "$out"
export TMPDIR=${TMPDIR:-/dev/shm} PYTHONPATH="src:python-tools${PYTHONPATH:+:$PYTHONPATH}"
python=(.venv/bin/python -B scripts/run_python.py -B)
main=("${python[@]}" scripts/phase_exit_challenge.py)
degron=("${python[@]}" scripts/phase_exit_challenge_degron.py)
f="$out/phase_exit_challenge_frozen.json.gz"
c="$out/phase_exit_challenge_early.json.gz"
"${main[@]}" freeze "$raw" "$f"
"${main[@]}" calibrate "$raw" "$f" "$c"
"${main[@]}" score "$raw" "$f" "$c" "$out/phase_exit_challenge_scores.json.gz" --hashes "$(sha256sum "$f" | cut -d' ' -f1)" "$(sha256sum "$c" | cut -d' ' -f1)"
g="$out/phase_exit_challenge_degron_frozen.json.gz"
"${degron[@]}" freeze "$raw" "$g"
"${degron[@]}" score "$raw" "$g" "$out/phase_exit_challenge_degron_scores.json.gz" --sha256 "$(sha256sum "$g" | cut -d' ' -f1)"

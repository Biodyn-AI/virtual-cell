#!/bin/sh
# Root alone launches a reviewed stage. There is no automatic stage chaining.
set -eu
cd /home/ubuntu/virtual-human-cell
ulimit -c 0
export PYTHONDONTWRITEBYTECODE=1
exec timeout --signal=TERM --kill-after=5s 240s taskset -c 0 \
  .venv/bin/python -B scripts/run_python.py -B scripts/ram_schema_access.py "$@"

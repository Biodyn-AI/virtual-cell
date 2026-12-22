#!/bin/bash
set -eu
cd /home/ubuntu/virtual-human-cell
ulimit -S -c 0
ulimit -H -c 0
exec env -i HOME="${HOME:?}" PATH=/usr/bin:/bin LC_ALL=C PYTHONDONTWRITEBYTECODE=1 \
  /usr/bin/timeout --signal=TERM --kill-after=5s 900s /usr/bin/taskset -c 0 \
  .venv/bin/python -B scripts/run_python.py -B scripts/launch_three_gene_resources.py "$@"

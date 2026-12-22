#!/bin/bash
# The outer bound covers authentication/receipts; the child has its own300s bound.
set -euo pipefail
umask 077
ulimit -c 0
cd /home/ubuntu/virtual-human-cell
exec /usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C \
    /usr/bin/timeout --signal=TERM --kill-after=5s 330s \
    .venv/bin/python -S -B -X pycache_prefix=/home/ubuntu/.cache/vhcell-ampk-recovery-v1/not_used_pycache \
    scripts/run_python.py -S -B -X pycache_prefix=/home/ubuntu/.cache/vhcell-ampk-recovery-v1/not_used_pycache \
    scripts/launch_ampk_runtime_recovery.py "$@"

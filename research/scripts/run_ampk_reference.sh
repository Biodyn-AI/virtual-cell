#!/bin/bash
set -euo pipefail
umask 077
ulimit -c 0
cd /home/ubuntu/virtual-human-cell
exec /usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C \
    /usr/bin/timeout --signal=TERM --kill-after=5s 240s \
    .venv/bin/python -S -B -X pycache_prefix=/home/ubuntu/.cache/vhcell-ampk-recovery-v1/reference_bootstrap_not_used \
    scripts/run_python.py -S -B -X pycache_prefix=/home/ubuntu/.cache/vhcell-ampk-recovery-v1/reference_bootstrap_not_used \
    scripts/launch_ampk_reference.py "$@"

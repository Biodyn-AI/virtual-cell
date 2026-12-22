#!/bin/sh
# No dependency payload action is allowed until the Python launcher authenticates
# a separately frozen root-reviewed protocol. Package binaries are never run.
set -eu
cd /home/ubuntu/virtual-human-cell
export PYTHONDONTWRITEBYTECODE=1
exec /usr/bin/timeout --signal=TERM --kill-after=5s 315 \
  /home/ubuntu/virtual-human-cell/.venv/bin/python \
  /home/ubuntu/virtual-human-cell/scripts/supervise_lm_payloads.py "$@"

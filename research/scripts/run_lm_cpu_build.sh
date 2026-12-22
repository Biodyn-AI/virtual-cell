#!/bin/sh
# Outer timeout is independent of the reused per-command owned-tree watchdog.
# This wrapper records failures even if the build driver exits before a result.
set -eu
cd /home/ubuntu/virtual-human-cell
test "$#" -eq 4
test "$1" = --protocol
test "$3" = --protocol-sha
test ! -e runs/lm_cpu_build_v1.log
test ! -e results/isosplicer_lm_cpu_build_v1_exit.json
umask 077
set +e
PYTHONDONTWRITEBYTECODE=1 /usr/bin/timeout --signal=TERM --kill-after=10s 900 \
  /home/ubuntu/virtual-human-cell/.venv/bin/python \
  /home/ubuntu/virtual-human-cell/scripts/build_lm_cpu.py run "$@" \
  > runs/lm_cpu_build_v1.log 2>&1
build_status=$?
set -e
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python - "$build_status" "$2" "$4" <<'PY'
from pathlib import Path
import hashlib,json,sys
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
code=int(sys.argv[1]);protocol=Path(sys.argv[2]);expected=sys.argv[3]
result=Path('results/isosplicer_lm_cpu_build_v1.json')
log=Path('runs/lm_cpu_build_v1.log')
receipt={'external_timeout_exit_code':code,'protocol_SHA256':expected,
         'protocol_unchanged_at_wrapper_exit':digest(protocol)==expected,
         'log_bytes':log.stat().st_size,'log_SHA256':digest(log),
         'result_exists':result.exists(),
         'result_SHA256':digest(result) if result.exists() else None}
body=json.dumps(receipt,indent=2)+'\n'
total=log.stat().st_size+(result.stat().st_size if result.exists() else 0)+len(body.encode())
if total>128*1024 or len(body.encode())>16*1024 or log.stat().st_size>32*1024:
    raise RuntimeError('Build aggregate durable-output cap')
with Path('results/isosplicer_lm_cpu_build_v1_exit.json').open('x') as handle: handle.write(body)
print(json.dumps(receipt))
PY
exit "$build_status"

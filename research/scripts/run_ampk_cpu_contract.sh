#!/bin/bash
# Whole-wrapper bound. Its child solver watchdog independently remains120s.
set -u
cd /home/ubuntu/virtual-human-cell
umask 077
ulimit -c 0
ampk_log=runs/ampk_cpu_contract_supervisor_v1.log
ampk_exit=runs/ampk_cpu_contract_whole_exit_v1.json
test ! -e "$ampk_log" && test ! -e "$ampk_exit" || exit 2
ampk_bootstrap=$(/usr/bin/mktemp -d /run/user/1000/vhcell-ampk-contract-bootstrap-XXXXXXXX)
ampk_command=(/usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C PYTHONDONTWRITEBYTECODE=1
  /usr/bin/timeout --signal=TERM --kill-after=5s 150s
  .venv/bin/python -S -B -X "pycache_prefix=$ampk_bootstrap" scripts/run_python.py
  -S -B -X "pycache_prefix=$ampk_bootstrap" scripts/launch_ampk_cpu_contract.py
  --bootstrap-private-prefix "$ampk_bootstrap" "$@")
"${ampk_command[@]}" > "$ampk_log" 2>&1
ampk_status=$?
# Keep a whole-wrapper timeout/import failure receipt even if no inner exit was
# produced. This writer is separately bounded and imports only standard library.
/usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C PYTHONDONTWRITEBYTECODE=1 /usr/bin/timeout --kill-after=2s 5s .venv/bin/python -S -B -X "pycache_prefix=$ampk_bootstrap" - "$ampk_status" "$ampk_log" "$ampk_exit" "$0" "$ampk_bootstrap" "${ampk_command[@]}" <<'PY'
import hashlib,json,os,resource,sys
from pathlib import Path
os.sched_setaffinity(0,{0})
status=int(sys.argv[1]);log=Path(sys.argv[2]);output=Path(sys.argv[3]);script=Path(sys.argv[4])
record={'returncode':status,'passed':status==0,'whole_wrapper_timeout_seconds':150,
 'whole_wrapper_kill_after_seconds':5,'child_timeout_watchdog_seconds':120,
 'scope':'150s covers wrapper authentication, child supervision and inner receipts; this stdlib exit writer is separately bounded5s/kill2.',
 'bootstrap_private_prefix':sys.argv[5],'command':sys.argv[6:],'core_limits':list(resource.getrlimit(resource.RLIMIT_CORE)),
 'shell_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),
 'supervisor_log_bytes':log.stat().st_size,'supervisor_log_sha256':hashlib.sha256(log.read_bytes()).hexdigest()}
body=(json.dumps(record,indent=2)+'\n').encode()
if len(body)>8192:raise RuntimeError('Whole-exit receipt cap')
with output.open('xb') as stream:stream.write(body)
PY
ampk_writer_status=$?
if [ "$ampk_writer_status" -ne 0 ]; then exit "$ampk_writer_status"; fi
exit "$ampk_status"

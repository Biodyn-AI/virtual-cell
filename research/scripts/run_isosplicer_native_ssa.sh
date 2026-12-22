#!/bin/sh
# One newly frozen source-hook job; no retry or source patch.
set -eu
cd /home/ubuntu/virtual-human-cell
test "$#" -eq 4
test "$1" = --protocol
test "$3" = --protocol-sha
test ! -e runs/isosplicer_native_ssa_v1.log
test ! -e results/isosplicer_native_ssa_v1.json
test ! -e results/isosplicer_native_ssa_v1_exit.json
test ! -e artifacts/isosplicer_native_ssa_v1_raw.tar.gz
umask 077
ulimit -c 0
set +e
PYTHONDONTWRITEBYTECODE=1 /usr/bin/timeout --signal=TERM --kill-after=5s 180 \
  /home/ubuntu/virtual-human-cell/.venv/bin/python \
  /home/ubuntu/virtual-human-cell/scripts/reproduce_isosplicer_native_ssa.py --mode run "$@" \
  > runs/isosplicer_native_ssa_v1.log 2>&1
ssa_status=$?
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python - "$ssa_status" "$2" "$4" <<'PY'
from pathlib import Path
import hashlib,json,resource,sys
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
result=Path('results/isosplicer_native_ssa_v1.json')
log=Path('runs/isosplicer_native_ssa_v1.log')
protocol=Path(sys.argv[2]);expected=sys.argv[3];code=int(sys.argv[1])
match=sha(protocol)==expected;pins_ok=False
if match:
    pins=json.loads(protocol.read_text()).get('input_sha256',{})
    pins_ok=bool(pins) and all(sha(name)==value for name,value in pins.items())
if result.exists() and result.stat().st_size>65536: raise RuntimeError('Construction result cap')
body=json.loads(result.read_text()) if result.is_file() else {}
core=list(resource.getrlimit(resource.RLIMIT_CORE))
archive=Path('artifacts/isosplicer_native_ssa_v1_raw.tar.gz');raw=body.get('raw_archive') or {}
archive_ok=archive.is_file() and archive.stat().st_size<=1048576 and sha(archive)==raw.get('SHA256')
passed=(code==0 and match and pins_ok and core==[0,0] and body.get('passed') is True
        and body.get('protocol_SHA256')==expected and archive_ok
        and body.get('source_or_kinetic_parameters_modified') is False)
receipt={'passed':passed,'controller_returncode':code,'protocol_SHA256':expected,
    'protocol_unchanged_at_exit':match,'all_frozen_input_pins_match':pins_ok,
    'result_SHA256':sha(result) if result.is_file() else None,
    'log_bytes':log.stat().st_size,'log_SHA256':sha(log),'core_limits':core,
    'external_whole_invocation_wall_seconds':180,'KILL_grace_seconds':5,
    'compressed_raw_preservation_verified':archive_ok,'raw_archive_SHA256':sha(archive) if archive.is_file() else None,
    'scope':'One unchanged source single-gene hook trajectory; no experimental fit or closed resource claim.'}
encoded=(json.dumps(receipt,indent=2)+'\n').encode()
if len(encoded)>16384 or log.stat().st_size>32768 or len(encoded)+log.stat().st_size+(result.stat().st_size if result.is_file() else 0)>131072:
    raise RuntimeError('Construction aggregate durable-output cap')
out=Path('results/isosplicer_native_ssa_v1_exit.json')
with out.open('xb') as handle: handle.write(encoded)
print(json.dumps({'passed':passed,'exit_SHA256':sha(out)}))
if not passed: raise SystemExit(1)
PY
receipt_status=$?
set -e
if test "$ssa_status" -ne 0; then exit "$ssa_status"; fi
exit "$receipt_status"

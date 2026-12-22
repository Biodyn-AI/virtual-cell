#!/bin/sh
# External whole-invocation bound; the controller never enters an SSA solver.
set -eu
cd /home/ubuntu/virtual-human-cell
test "$#" -eq 4
test "$1" = --protocol
test "$3" = --protocol-sha
test ! -e runs/isosplicer_native_construction_v1.log
test ! -e results/isosplicer_native_construction_v1.json
test ! -e results/isosplicer_native_construction_v1_exit.json
umask 077
ulimit -c 0
set +e
PYTHONDONTWRITEBYTECODE=1 /usr/bin/timeout --signal=TERM --kill-after=5s 65 \
  /home/ubuntu/virtual-human-cell/.venv/bin/python \
  /home/ubuntu/virtual-human-cell/scripts/reproduce_isosplicer_native_construction.py --mode run "$@" \
  > runs/isosplicer_native_construction_v1.log 2>&1
construction_status=$?
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python - "$construction_status" "$2" "$4" <<'PY'
from pathlib import Path
import hashlib,json,resource,sys
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
result=Path('results/isosplicer_native_construction_v1.json')
log=Path('runs/isosplicer_native_construction_v1.log')
protocol=Path(sys.argv[2]);expected=sys.argv[3];code=int(sys.argv[1])
match=sha(protocol)==expected;pins_ok=False
if match:
    pins=json.loads(protocol.read_text()).get('input_sha256',{})
    pins_ok=bool(pins) and all(sha(name)==value for name,value in pins.items())
if result.exists() and result.stat().st_size>65536: raise RuntimeError('Construction result cap')
body=json.loads(result.read_text()) if result.is_file() else {}
core=list(resource.getrlimit(resource.RLIMIT_CORE))
passed=(code==0 and match and pins_ok and core==[0,0] and body.get('passed') is True
        and body.get('protocol_SHA256')==expected and body.get('SSA_calls')==0
        and body.get('source_or_parameters_modified') is False)
receipt={'passed':passed,'controller_returncode':code,'protocol_SHA256':expected,
    'protocol_unchanged_at_exit':match,'all_frozen_input_pins_match':pins_ok,
    'result_SHA256':sha(result) if result.is_file() else None,
    'log_bytes':log.stat().st_size,'log_SHA256':sha(log),'core_limits':core,
    'external_whole_invocation_wall_seconds':65,'KILL_grace_seconds':5,
    'SSA_calls':body.get('SSA_calls'),
    'scope':'Genuine source-default native construction/save equivalence only; no hook or SSA execution.'}
encoded=(json.dumps(receipt,indent=2)+'\n').encode()
if len(encoded)>16384 or log.stat().st_size>32768 or len(encoded)+log.stat().st_size+(result.stat().st_size if result.is_file() else 0)>131072:
    raise RuntimeError('Construction aggregate durable-output cap')
out=Path('results/isosplicer_native_construction_v1_exit.json')
with out.open('xb') as handle: handle.write(encoded)
print(json.dumps({'passed':passed,'exit_SHA256':sha(out)}))
if not passed: raise SystemExit(1)
PY
receipt_status=$?
set -e
if test "$construction_status" -ne 0; then exit "$construction_status"; fi
exit "$receipt_status"

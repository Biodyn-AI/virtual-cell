#!/bin/sh
# Separate read-only worker. No native LM environment or engine invocation.
set -eu
cd /home/ubuntu/virtual-human-cell
test "$#" -eq 4
test "$1" = --protocol
test "$3" = --protocol-sha
test ! -e runs/lm_conformance_readback_v1.log
test ! -e results/isosplicer_lm_conformance_readback_v1.json
test ! -e results/isosplicer_lm_conformance_readback_v1_exit.json
umask 077
ulimit -c 0
set +e
/usr/bin/timeout --signal=TERM --kill-after=5s 30 \
  /usr/bin/env -i HOME="$HOME" PATH=/usr/bin:/bin LC_ALL=C \
  PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTHONPATH=/home/ubuntu/virtual-human-cell/artifacts/tools/hdf5_reader_v1/site-packages \
  /home/ubuntu/virtual-human-cell/.venv/bin/python \
  /home/ubuntu/virtual-human-cell/scripts/read_lm_conformance_saved.py run "$@" \
  --output results/isosplicer_lm_conformance_readback_v1.json \
  > runs/lm_conformance_readback_v1.log 2>&1
readback_status=$?
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python - "$readback_status" "$2" "$4" <<'PY'
from pathlib import Path
import hashlib,json,resource,sys
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
result=Path('results/isosplicer_lm_conformance_readback_v1.json');log=Path('runs/lm_conformance_readback_v1.log')
protocol=Path(sys.argv[2]);expected=sys.argv[3];code=int(sys.argv[1]);match=digest(protocol)==expected
pins_ok=False
if match:
    pins=json.loads(protocol.read_text())['input_sha256']
    pins_ok=bool(pins) and all(digest(p)==h for p,h in pins.items())
body=json.loads(result.read_text()) if result.is_file() else {}
core=list(resource.getrlimit(resource.RLIMIT_CORE))
passed=code==0 and match and pins_ok and body.get('passed') is True and body.get('original_full_run_passed') is False and body.get('new_SSA_or_engine_import_calls')==0 and core==[0,0]
receipt={'passed':passed,'controller_returncode':code,'protocol_sha256':expected,
    'protocol_unchanged_at_wrapper_exit':match,'source_input_pins_match':pins_ok,
    'result_sha256':digest(result) if result.is_file() else None,
    'log_bytes':log.stat().st_size,'log_sha256':digest(log),'core_limits':core,
    'external_wall_seconds':30,'external_KILL_grace_seconds':5,'new_SSA_requested':False,
    'scope':'Read-only reuse of authenticated retained files; original native job remains failed.'}
encoded=(json.dumps(receipt,indent=2,allow_nan=False)+'\n').encode()
if len(encoded)>16384 or log.stat().st_size>32768 or len(encoded)+log.stat().st_size+(result.stat().st_size if result.is_file() else 0)>131072:
    raise RuntimeError('Readback aggregate durable output cap; prior evidence preserved')
with Path('results/isosplicer_lm_conformance_readback_v1_exit.json').open('xb') as stream:stream.write(encoded)
print(json.dumps({'passed':passed,'exit_sha256':digest('results/isosplicer_lm_conformance_readback_v1_exit.json')}))
if not passed:raise SystemExit(1)
PY
receipt_status=$?
set -e
if test "$readback_status" -ne 0; then exit "$readback_status"; fi
exit "$receipt_status"

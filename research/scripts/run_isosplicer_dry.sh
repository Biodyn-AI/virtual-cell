#!/bin/sh
# Source functions + recorder only. No native/Excel environment is provided.
set -eu
cd /home/ubuntu/virtual-human-cell
test "$#" -eq 4
test "$1" = --protocol
test "$3" = --protocol-sha
test ! -e runs/isosplicer_dry_v1.log
test ! -e results/isosplicer_dry_v1.json
test ! -e results/isosplicer_dry_v1_exit.json
umask 077
ulimit -c 0
set +e
/usr/bin/timeout --signal=TERM --kill-after=5s 30 \
  /usr/bin/env -i HOME="$HOME" PATH=/usr/bin:/bin LC_ALL=C PYTHONHASHSEED=0 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/ubuntu/virtual-human-cell/.venv/bin/python \
  /home/ubuntu/virtual-human-cell/scripts/run_python.py \
  /home/ubuntu/virtual-human-cell/scripts/check_isosplicer_dry.py run "$@" \
  --output results/isosplicer_dry_v1.json > runs/isosplicer_dry_v1.log 2>&1
dry_status=$?
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python - "$dry_status" "$2" "$4" <<'PY'
from pathlib import Path
import hashlib,json,resource,sys
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
protocol=Path(sys.argv[2]);match=sha(protocol)==sys.argv[3];pins_ok=False
if match:
    pins=json.loads(protocol.read_text())['input_sha256']
    pins_ok=bool(pins) and all(sha(p)==h for p,h in pins.items())
result=Path('results/isosplicer_dry_v1.json');log=Path('runs/isosplicer_dry_v1.log')
body=json.loads(result.read_text()) if result.is_file() else {};core=list(resource.getrlimit(resource.RLIMIT_CORE))
passed=int(sys.argv[1])==0 and match and pins_ok and body.get('passed') is True and body.get('native_model_constructed') is False and body.get('LM_pyLM_HDF5_Excel_or_SSA_calls')==0 and core==[0,0]
receipt={'passed':passed,'controller_returncode':int(sys.argv[1]),'protocol_sha256':sys.argv[3],
    'protocol_unchanged_at_wrapper_exit':match,'source_input_pins_match':pins_ok,
    'result_sha256':sha(result) if result.is_file() else None,'log_sha256':sha(log),'log_bytes':log.stat().st_size,
    'core_limits':core,'external_wall_seconds':30,'external_KILL_grace_seconds':5,
    'scope':'One source AST/in-memory recorder dry construction only; no native gene model/SSA.'}
encoded=(json.dumps(receipt,indent=2,allow_nan=False)+'\n').encode()
if len(encoded)>16384 or log.stat().st_size>16384 or len(encoded)+log.stat().st_size+(result.stat().st_size if result.is_file() else 0)>131072:
    raise RuntimeError('Dry aggregate durable output cap; prior evidence preserved')
with Path('results/isosplicer_dry_v1_exit.json').open('xb') as stream:stream.write(encoded)
print(json.dumps({'passed':passed,'exit_sha256':sha('results/isosplicer_dry_v1_exit.json')}))
if not passed:raise SystemExit(1)
PY
receipt_status=$?
set -e
if test "$dry_status" -ne 0; then exit "$dry_status"; fi
exit "$receipt_status"

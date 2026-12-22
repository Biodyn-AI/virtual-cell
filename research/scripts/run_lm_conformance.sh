#!/bin/sh
# One reviewed controller invocation. This wrapper performs no native import.
set -eu
cd /home/ubuntu/virtual-human-cell
test "$#" -eq 4
test "$1" = --protocol
test "$3" = --protocol-sha
test ! -e runs/lm_conformance_v1.log
test ! -e results/isosplicer_lm_conformance_v1.json
test ! -e results/isosplicer_lm_conformance_v1_exit.json
umask 077
ulimit -c 0
set +e
PYTHONDONTWRITEBYTECODE=1 /usr/bin/timeout --signal=TERM --kill-after=5s 65 \
  /home/ubuntu/virtual-human-cell/.venv/bin/python \
  /home/ubuntu/virtual-human-cell/scripts/reproduce_lm_conformance.py run "$@" \
  --output results/isosplicer_lm_conformance_v1.json \
  > runs/lm_conformance_v1.log 2>&1
conformance_status=$?
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python - "$conformance_status" "$2" "$4" <<'PY'
from pathlib import Path
import hashlib,json,resource,sys


def digest(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(65536),b''):checksum.update(chunk)
    return checksum.hexdigest()


def finish(controller_status,protocol,expected):
    result=Path('results/isosplicer_lm_conformance_v1.json')
    log=Path('runs/lm_conformance_v1.log')
    exit_path=Path('results/isosplicer_lm_conformance_v1_exit.json')
    if exit_path.exists():raise FileExistsError(exit_path)
    protocol_match=digest(protocol)==expected
    source_match=False;source_error=None;result_passed=False;result_error=None
    pin_count=0
    if protocol_match:
        try:
            pins=json.loads(Path(protocol).read_text())['input_sha256'];pin_count=len(pins)
            source_match=bool(pins) and all(digest(Path(name))==value for name,value in pins.items())
        except Exception as error:source_error=type(error).__name__+': '+str(error)
    else:source_error='Frozen protocol changed; its current pin list was not trusted.'
    if result.is_file():
        try:result_passed=json.loads(result.read_text()).get('passed') is True
        except Exception as error:result_error=type(error).__name__+': '+str(error)
    core=list(resource.getrlimit(resource.RLIMIT_CORE))
    before_bytes=log.stat().st_size+(result.stat().st_size if result.is_file() else 0)
    log_bound=log.stat().st_size<=32768
    receipt={'passed':controller_status==0 and protocol_match and source_match and result_passed and core==[0,0] and log_bound,
        'controller_returncode':controller_status,'protocol_sha256':expected,
        'protocol_unchanged_at_wrapper_exit':protocol_match,'source_input_pins_match':source_match,
        'source_input_pin_count':pin_count,'source_pin_error':source_error,
        'result_exists':result.is_file(),'result_passed':result_passed,'result_parse_error':result_error,
        'result_sha256':digest(result) if result.is_file() else None,
        'log_bytes':log.stat().st_size,'log_sha256':digest(log),'log_bound_passed':log_bound,
        'core_limits':core,'external_controller_wall_seconds':65,'external_KILL_grace_seconds':5,
        'CPU_budget_scope':'30s aggregate POST-AUTHENTICATION controller/worker WORK CPU. Controller startup and initial byte authentication are excluded from its reported work counter.',
        'wall_budget_scope':'External timeout covers the whole controller invocation including startup/authentication; bounded wrapper exit bookkeeping follows it.',
        'durable_bytes_before_this_exit':before_bytes,'maximum_aggregate_durable_bytes':131072,
        'scope':'Direct LM synthetic conformance only; no biological model, pyLM or mixed-HDF5 process.'}
    encoded=(json.dumps(receipt,indent=2,allow_nan=False)+'\n').encode()
    if len(encoded)>16384 or before_bytes+len(encoded)>131072:
        raise RuntimeError('Aggregate durable cap exceeded; prior result/log preserved without rewriting')
    with exit_path.open('xb') as stream:stream.write(encoded)
    return receipt


if __name__=='__main__':
    receipt=finish(int(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
    print(json.dumps({'passed':receipt['passed'],'exit_sha256':digest('results/isosplicer_lm_conformance_v1_exit.json')}))
    if not receipt['passed']:raise SystemExit(1)
PY
receipt_status=$?
set -e
if test "$conformance_status" -ne 0; then exit "$conformance_status"; fi
exit "$receipt_status"

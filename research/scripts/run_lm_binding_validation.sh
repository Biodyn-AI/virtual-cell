#!/bin/sh
set -eu
cd /home/ubuntu/virtual-human-cell
test "$#" -eq 4
test "$1" = --protocol
test "$3" = --protocol-sha
test ! -e runs/lm_binding_validation_v1.log
test ! -e results/isosplicer_lm_binding_validation_v1_exit.json
umask 077
set +e
PYTHONDONTWRITEBYTECODE=1 /usr/bin/timeout --signal=TERM --kill-after=10s 60 \
  /home/ubuntu/virtual-human-cell/.venv/bin/python \
  /home/ubuntu/virtual-human-cell/scripts/validate_lm_cpu_binding.py run "$@" \
  > runs/lm_binding_validation_v1.log 2>&1
validation_status=$?
set -e
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python - "$validation_status" "$2" "$4" <<'PY'
from pathlib import Path
import hashlib,json,sys
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
result=Path('results/isosplicer_lm_binding_validation_v1.json');log=Path('runs/lm_binding_validation_v1.log');protocol=Path(sys.argv[2])
receipt={'external_timeout_exit_code':int(sys.argv[1]),'protocol_SHA256':sys.argv[3],
         'protocol_unchanged_at_wrapper_exit':digest(protocol)==sys.argv[3],
         'result_exists':result.exists(),'result_SHA256':digest(result) if result.exists() else None,
         'log_bytes':log.stat().st_size,'log_SHA256':digest(log)}
body=json.dumps(receipt,indent=2)+'\n'
if log.stat().st_size>32*1024 or len(body.encode())>16*1024 or log.stat().st_size+(result.stat().st_size if result.exists() else 0)+len(body.encode())>128*1024:raise RuntimeError('Postbuild durable-output cap')
with Path('results/isosplicer_lm_binding_validation_v1_exit.json').open('x') as handle:handle.write(body)
print(json.dumps(receipt))
PY
exit "$validation_status"

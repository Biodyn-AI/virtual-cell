"""One metadata inspection, bounded externally; preserve status and raw log."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import time

root = Path('/home/ubuntu/virtual-human-cell')
os.chdir(root)
log = root / 'runs/lm_cpu_prebuilt_inspection_v1.log'
receipt = root / 'results/isosplicer_lm_cpu_prebuilt_inspection_v1_exit.json'
if log.exists() or receipt.exists():
    raise SystemExit('Fresh inspection log/exit required')
started = time.monotonic()
command = ['timeout', '--signal=TERM', '--kill-after=5s', '180', '/usr/bin/python3', 'scripts/inspect_lm_cpu_prebuilt.py']
environment = {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C', 'PYTHONDONTWRITEBYTECODE': '1'}
with log.open('xb') as handle:
    completed = subprocess.run(command, env=environment, stdout=handle, stderr=subprocess.STDOUT)
with receipt.open('x') as handle:
    json.dump({'returncode': completed.returncode, 'wall_seconds': time.monotonic() - started,
               'command': command, 'supervisor_SHA256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'inspection_code_SHA256': hashlib.sha256((root / 'scripts/inspect_lm_cpu_prebuilt.py').read_bytes()).hexdigest(),
               'upstream_engine_execution': False}, handle, indent=2)

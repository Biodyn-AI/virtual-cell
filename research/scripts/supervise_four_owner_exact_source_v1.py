#!/usr/bin/env python3
"""Permanent one-shot launcher; adds input checks without changing frozen LP code."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path('/home/ubuntu/virtual-human-cell')
PROTOCOL = ROOT / 'models/four_owner_exact_source_protocol_v1.json'
EXPECTED = 'dc73d9cbc9dba36663d373cce94be9d1cb0f8350c3adbf0a240ad6ac36f46976'
STEM = ROOT / 'runs/four_owner_exact_source_v1'
SCRIPT = Path(__file__).resolve()

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')

def authenticate():
    if digest(PROTOCOL) != EXPECTED:
        raise RuntimeError('Frozen protocol changed')
    plan = json.loads(PROTOCOL.read_text())
    if len(plan['input_SHA256']) != 78:
        raise RuntimeError('Expected exactly 78 registered input pins')
    for name, expected in plan['input_SHA256'].items():
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or digest(path) != expected:
            raise RuntimeError('Registered input changed: ' + name)
    return plan

def inner():
    authenticate()
    spec = importlib.util.spec_from_file_location('frozen_exact_driver', ROOT / 'scripts/run_four_owner_exact_lp.py')
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    native_call = driver.invoke_sparse_cli
    events = []
    started = time.monotonic()
    def guarded_call(*args, **kwargs):
        authenticate()
        call = len(events) // 2
        if call >= 4:
            raise RuntimeError('More than four source CLI invocations requested')
        events.append({'call': call, 'stage': 'before', 'inputs_checked': 78,
                       'protocol_SHA256': EXPECTED, 'elapsed_seconds': time.monotonic() - started})
        write(STEM / 'invocation_input_auth.json', events)
        try:
            return native_call(*args, **kwargs)
        finally:
            authenticate()
            events.append({'call': call, 'stage': 'after', 'inputs_checked': 78,
                           'protocol_SHA256': EXPECTED, 'elapsed_seconds': time.monotonic() - started})
            write(STEM / 'invocation_input_auth.json', events)
    driver.invoke_sparse_cli = guarded_call
    try:
        driver.run(PROTOCOL, EXPECTED)
    finally:
        authenticate()
    if len(events) != 8:
        raise RuntimeError('Expected four completed CLI invocations')

def main():
    os.chdir(ROOT)
    for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[key] = '1'
    if hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    if '--inner' in sys.argv:
        inner()
        return
    authenticate()
    log = Path(str(STEM) + '.launch.log')
    exit_path = Path(str(STEM) + '.exit.json')
    if STEM.exists() or log.exists() or exit_path.exists():
        raise RuntimeError('Fresh source output/log/exit required; no duplicate launch')
    command = ['timeout', '--signal=TERM', '--kill-after=5s', '300', sys.executable,
               str(ROOT / 'scripts/run_python.py'), str(SCRIPT), '--inner']
    started = time.monotonic()
    with log.open('xb') as handle:
        completed = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
    integrity_error = None
    try:
        authenticate()
    except Exception as error:
        integrity_error = str(error)
    artifacts = [p for p in STEM.rglob('*') if p.is_file()] if STEM.exists() else []
    total = sum(p.stat().st_size for p in artifacts) + SCRIPT.stat().st_size + log.stat().st_size
    receipt = {'returncode': completed.returncode, 'wall_seconds': time.monotonic() - started,
               'command': command, 'protocol_SHA256': EXPECTED, 'supervisor_SHA256': digest(SCRIPT),
               'all_78_inputs_and_protocol_unchanged_at_exit': integrity_error is None,
               'integrity_error': integrity_error, 'artifact_bytes_before_exit_receipt': total,
               'job_artifact_cap_bytes': 4 * 1024**2, 'native_source_retry': False}
    payload = json.dumps(receipt, indent=2) + '\n'
    receipt['all_job_artifact_bytes'] = total + len(payload.encode()) + 64
    write(exit_path, receipt)
    if completed.returncode or integrity_error or receipt['all_job_artifact_bytes'] > 4 * 1024**2:
        raise SystemExit(completed.returncode or 1)

if __name__ == '__main__':
    main()

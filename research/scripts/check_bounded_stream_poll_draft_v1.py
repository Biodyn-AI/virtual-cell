"""Run ten bounded synthetic repeats of the reviewed cleanup-poll draft only."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    'scripts/stage_lm_payloads.py': '706fa8c483107fb6f45d8e0c50b9cd1b325b9ecc072f49d1413b608d60b1805d',
    'tests/test_lm_payload_stage.py': 'e4047fb8617bc7064aa2443315fc4b91943691533ba1de8ff212d8119c90f2e2',
    'scripts/supervise_lm_payloads.py': '2aea1271da05b53ce41f650bdd119052041448466da5b7238a1488868e96009d',
    'code_history/test_lm_payload_stage_poll_correction_DRAFT_v1.py': '0c343eeb09cffb0b876ca47be6a6fef0310157a2e240f2c44dc030f52763cbca',
}


def authenticate():
    for name, expected in PINS.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Frozen/draft source changed: ' + name)


def main():
    os.chdir(ROOT)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    authenticate()
    destination = ROOT / 'results/bounded_stream_poll_draft_repeats_v1.json'
    log_path = ROOT / 'results/bounded_stream_poll_draft_repeats_v1.log'
    if destination.exists() or log_path.exists():
        raise ValueError('Fresh result paths required')
    command = [str(ROOT / '.venv/bin/python'), 'scripts/run_python.py', '-m', 'pytest', '-q',
               'code_history/test_lm_payload_stage_poll_correction_DRAFT_v1.py::StagingControls::test_dead_leader_descendant_holding_stdout_is_still_killed']
    records = []
    passed = True
    with log_path.open('xb') as log:
        for repeat in range(1, 11):
            authenticate()
            started = time.monotonic()
            try:
                completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=5)
                output = completed.stdout
                returncode = completed.returncode
                rescue = False
            except subprocess.TimeoutExpired as error:
                output = error.stdout or b''
                returncode = None
                rescue = True
            elapsed = time.monotonic() - started
            if len(output) > 16384:
                raise ValueError('Single-case output cap exceeded')
            log.write(('REPEAT ' + str(repeat) + '\n').encode() + output)
            log.flush()
            records.append({'repeat': repeat, 'returncode': returncode, 'elapsed_seconds': elapsed,
                            'output_sha256': hashlib.sha256(output).hexdigest(), 'outer_timeout_rescue': rescue})
            if returncode != 0 or rescue:
                passed = False
                break
    authenticate()
    receipt = {'created_utc': datetime.now(timezone.utc).isoformat(), 'passed': passed and len(records) == 10,
               'producer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'frozen_and_draft_source_sha256': PINS, 'command_argv': command,
               'CPU_affinity': sorted(os.sched_getaffinity(0)), 'repeats': records,
               'all_frozen_inputs_unchanged_after': True, 'main_test_modified': False,
               'extra_rescues': sum(row['outer_timeout_rescue'] for row in records),
               'new_network_or_model_calls': 0, 'log_sha256': hashlib.sha256(log_path.read_bytes()).hexdigest()}
    raw = (json.dumps(receipt, indent=2, allow_nan=False) + '\n').encode()
    if len(raw) > 16384 or log_path.stat().st_size > 32768:
        raise ValueError('Compact diagnostic output cap exceeded')
    with destination.open('xb') as stream:
        stream.write(raw)
    print(json.dumps({'passed': receipt['passed'], 'receipt_sha256': hashlib.sha256(raw).hexdigest()}))
    if not receipt['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

"""Record one approved, direct GNU-timeout XLSX conformance invocation."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
PREFIX = ROOT / 'runs/isosplicer_xlsx_v1'
PRIVATE = Path('/run/user') / str(os.getuid()) / 'vhcell-isosplicer-xlsx-v1'
PROTOCOL = 'models/isosplicer_xlsx_protocol_v1.json'
PROTOCOL_SHA = '6e12adba9f42de84d6bba2bc19c18fdc5f4a12ff05ccb802f613fea6d754f119'
APPROVALS = {
    'results/isosplicer_xlsx_root_prelaunch_review_v1.json': '6ff0a4d4121609a2e4b307e65639e0f2ee4dac116de65c613e46517c757a3c7c',
    'results/isosplicer_xlsx_independent_prelaunch_review_v1.json': '6c3018a1a3ae5ba3bb3f531a2fe91298d7996993d14dfa64ea85d4d96e4388f9',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def authenticate(pins):
    for name, expected in pins.items():
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        if path.is_symlink() or sha(path) != expected:
            raise ValueError('Registered input changed: ' + name)


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def output_files():
    return [p for p in PREFIX.parent.glob(PREFIX.name + '*') if p.is_file()] + ([p for p in PREFIX.rglob('*') if p.is_file()] if PREFIX.exists() else [])


def usage():
    phase = json.loads((ROOT / 'results/resource_budget_phase_v4.json').read_text())
    visible = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free
    if visible + phase['reserved_future_output_bytes'] >= 1024**3 or free - 131072 <= 1024**3:
        raise RuntimeError('Phase4 project/free-space guard failed')
    return {'project_path_visible_bytes': visible, 'filesystem_free_bytes': free}


def main():
    os.chdir(ROOT)
    if list(PREFIX.parent.glob(PREFIX.name + '*')) or PRIVATE.exists():
        raise ValueError('Fresh job and private paths required')
    authenticate({PROTOCOL: PROTOCOL_SHA, **APPROVALS})
    plan = json.loads((ROOT / PROTOCOL).read_text())
    pins = {**plan['input_sha256'], PROTOCOL: PROTOCOL_SHA, **APPROVALS,
            str(Path(__file__).resolve().relative_to(ROOT)): sha(Path(__file__))}
    authenticate(pins)
    before = usage()
    command = ['timeout', '--signal=TERM', '--kill-after=5s', '60s',
               str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/run_python.py'),
               str(ROOT / 'scripts/check_isosplicer_xlsx.py'), 'run', '--protocol', PROTOCOL,
               '--protocol-sha', PROTOCOL_SHA, '--output', 'runs/isosplicer_xlsx_v1']
    write(Path(str(PREFIX) + '.launch_manifest.json'), {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'launcher_pid': os.getpid(),
        'command_argv': command, 'cwd': str(ROOT), 'authenticated_input_sha256': pins,
        'limits': plan['limits'], 'resources_before': before,
        'scope': 'Direct GNU timeout; runner enforces one CPU/30 CPU seconds. No child supervisor, LM/SSA/parameters.'})
    started = time.monotonic()
    with Path(str(PREFIX) + '.launch.log').open('xb') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        write(Path(str(PREFIX) + '.process.json'), {'launcher_pid': os.getpid(), 'timeout_pid': child.pid})
        returncode = child.wait()
    receipt = {'returncode': returncode, 'elapsed_seconds': time.monotonic() - started,
               'protocol_sha256': PROTOCOL_SHA, 'passed': False}
    try:
        authenticate(pins)
        receipt['all_source_protocol_approval_pins_unchanged_after'] = True
        receipt['resources_after'] = usage()
        private_bytes = sum(p.stat().st_size for p in PRIVATE.rglob('*') if p.is_file())
        receipt['private_workbook_bytes'] = private_bytes
        if private_bytes > 65536:
            raise RuntimeError('Private64KiB cap exceeded')
        summary = PREFIX / 'summary.json'
        receipt['passed'] = returncode == 0 and summary.is_file() and json.loads(summary.read_text()).get('passed') is True
    except Exception as error:
        receipt['verification_error'] = type(error).__name__ + ': ' + str(error)
    receipt['artifact_sha256_before_exit'] = {str(p.relative_to(ROOT)): sha(p) for p in output_files()}
    receipt['durable_bytes_before_exit'] = sum(p.stat().st_size for p in output_files())
    write(Path(str(PREFIX) + '.exit.json'), receipt)
    if sum(p.stat().st_size for p in output_files()) > 131072:
        raise RuntimeError('Durable128KiB cap exceeded; all evidence retained')
    print(json.dumps({'passed': receipt['passed'], 'exit_sha256': sha(Path(str(PREFIX) + '.exit.json'))}))
    if not receipt['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

"""Supervise exactly one authorized frozen annotation stream and preserve its exit.

No network is opened here. Only the reviewed child driver can read the fixed
publisher body. This permanent wrapper records approval/source hashes and
bounded logs; it never retries, edits source, or normalizes rejected input.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
PREFIX = ROOT/'runs/isosplicer_gtf_stream_v2'
PROTOCOL = 'models/isosplicer_gtf_stream_protocol_v2.json'
PROTOCOL_SHA256 = '95655b280a402df3a86072e89a606e1d17f00b6f9b012179b29484f1140dbf65'
APPROVAL_PINS = {
    PROTOCOL: PROTOCOL_SHA256,
    'results/isosplicer_gtf_root_review_v2.json': '5d4a83cc34b38cc83877fc8262b6fe532595151ad3a7c3fb2c46b67273eb5783',
    'results/isosplicer_gtf_prelaunch_independent_review_v2.json': 'cf6ddc6a69a0952ceb5e3618679e0035597a8c675472f2d1229aa6c79dfcc405',
}
COMMAND = ['timeout', '--signal=TERM', '--kill-after=5s', '300s', '.venv/bin/python',
    'scripts/run_python.py', 'scripts/reconstruct_isosplicer_gene.py', 'run',
    '--protocol', PROTOCOL, '--protocol-sha', PROTOCOL_SHA256,
    '--output', 'runs/isosplicer_gtf_stream_v2']
GENE_LIMIT, SUPPORT_LIMIT, LOG_LIMIT = 131072, 32768, 8192


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def authenticate(pins):
    for relative, expected in pins.items():
        path = ROOT/relative
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT) or digest(path) != expected:
            raise ValueError('Input authentication failed: '+relative)


def outputs():
    found = []
    for path in ROOT.glob('runs/isosplicer_gtf_stream_v2*'):
        found.extend([path] if path.is_file() else [item for item in path.rglob('*') if item.is_file()])
    return found


def output_sizes():
    gene = sum(path.stat().st_size for path in outputs() if path.name in {'gene_rows.json', 'gene_rows.pending.json'})
    support = sum(path.stat().st_size for path in outputs() if path.name not in {'gene_rows.json', 'gene_rows.pending.json'})
    return {'gene_bytes': gene, 'supporting_bytes': support}


def resources(plan):
    phase = json.loads((ROOT/plan['phase_receipt']).read_text())
    visible = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())
    free = shutil.disk_usage(ROOT).free
    sizes = output_sizes()
    if (visible+phase['reserved_future_output_bytes'] >= plan['limits']['maximum_project_path_visible_bytes']
            or free < plan['limits']['minimum_filesystem_free_bytes']
            or sizes['gene_bytes'] > GENE_LIMIT or sizes['supporting_bytes'] > SUPPORT_LIMIT):
        raise ValueError('Project/free-space or retained-output budget exceeded')
    return {'project_path_visible_bytes': visible, 'filesystem_free_bytes': free, **sizes}


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def terminate(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try: process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL); process.wait()


def main():
    os.chdir(ROOT)
    started = time.monotonic()
    process, plan, pins = None, None, dict(APPROVAL_PINS)
    receipt = {'passed': False, 'supervisor_pid': os.getpid()}
    try:
        # The detaching parent opens this one empty exception-capture log.
        if any(path != Path(str(PREFIX)+'.supervisor.log') or path.stat().st_size for path in outputs()):
            raise ValueError('Fresh run and launch sidecar paths required')
        authenticate(APPROVAL_PINS)
        plan = json.loads((ROOT/PROTOCOL).read_text())
        if json.loads((ROOT/'results/isosplicer_gtf_root_review_v2.json').read_text()).get('root_technical_review_passed') is not True:
            raise ValueError('Pinned root technical approval required')
        supervisor = str(Path(__file__).resolve().relative_to(ROOT))
        pins.update(plan['input_sha256']); pins[supervisor] = digest(Path(__file__))
        authenticate(pins)
        affinity = {min(os.sched_getaffinity(0))}; os.sched_setaffinity(0, affinity)
        before = resources(plan)
        write(Path(str(PREFIX)+'.launch_manifest.json'), {
            'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
            'supervisor_pid': os.getpid(), 'supervisor': supervisor, 'supervisor_sha256': pins[supervisor],
            'authenticated_input_sha256': pins, 'command_argv': COMMAND, 'cwd': str(ROOT),
            'CPU_affinity': sorted(affinity), 'limits': plan['limits'], 'resources_before': before,
            'maximum_gene_bytes': GENE_LIMIT, 'maximum_supporting_bytes': SUPPORT_LIMIT,
            'maximum_log_bytes': LOG_LIMIT, 'scope': 'One authorized annotation stream, no retry or biological-model call.'})
        process = subprocess.Popen(COMMAND, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
        write(Path(str(PREFIX)+'.process.json'), {'supervisor_pid': os.getpid(), 'timeout_pid': process.pid})
        selector = selectors.DefaultSelector(); selector.register(process.stdout, selectors.EVENT_READ)
        logged, rejection = 0, None
        with Path(str(PREFIX)+'.launch.log').open('xb') as logfile:
            while selector.get_map():
                for key, _ in selector.select(.2):
                    content = os.read(key.fd, 16384)
                    if not content:
                        selector.unregister(key.fileobj); continue
                    remaining = LOG_LIMIT-logged
                    logfile.write(content[:remaining]); logfile.flush()
                    logged += min(len(content), remaining)
                    if len(content) > remaining: rejection = 'Bounded log limit exceeded'
                sizes = output_sizes()
                if sizes['gene_bytes'] > GENE_LIMIT or sizes['supporting_bytes'] > SUPPORT_LIMIT-8192:
                    rejection = 'Retained output budget exceeded or exit-receipt reserve approached'
                if time.monotonic()-started > 310: rejection = 'Supervisor safety deadline exceeded'
                if rejection: terminate(process)
        code = process.wait()
        authenticate(pins)
        after = resources(plan)
        artifact = PREFIX/'gene_rows.json'
        if code == 0 and (not artifact.is_file() or json.loads(artifact.read_text()).get('passed') is not True):
            rejection = 'Zero exit without an authenticated passing gene artifact'
        receipt.update({'passed': code == 0 and rejection is None, 'exit_code': code, 'rejection': rejection,
            'timeout_pid': process.pid, 'all_pins_and_approvals_reauthenticated_after': True,
            'resources_after': after, 'gene_artifact_sha256': digest(artifact) if artifact.is_file() else None})
    except BaseException as error:
        terminate(process)
        receipt.update({'passed': False, 'exit_code': process.returncode if process is not None else None,
                        'error_type': type(error).__name__, 'error': str(error)})
        try:
            authenticate(pins); receipt['all_pins_and_approvals_reauthenticated_after'] = True
        except BaseException as verification_error:
            receipt['all_pins_and_approvals_reauthenticated_after'] = False
            receipt['post_failure_authentication_error'] = str(verification_error)
        if plan is not None:
            try: receipt['resources_after'] = resources(plan)
            except BaseException as budget_error: receipt['resource_error'] = str(budget_error)
    receipt.update({'schema_version': 1, 'elapsed_seconds': time.monotonic()-started,
                    'protocol_sha256': PROTOCOL_SHA256, 'native_model_or_SSA_calls': 0,
                    'artifact_sha256_before_exit_receipt': {str(path.relative_to(ROOT)): digest(path) for path in outputs()}})
    write(Path(str(PREFIX)+'.exit.json'), receipt)
    sizes = output_sizes()
    if sizes['gene_bytes'] > GENE_LIMIT or sizes['supporting_bytes'] > SUPPORT_LIMIT:
        raise RuntimeError('Retained job output cap exceeded; files preserved')


if __name__ == '__main__': main()

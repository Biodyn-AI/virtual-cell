"""Run either frozen source-only audit with the existing owned-child watchdog."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
POLICY = 'results/resource_budget_phase_v40.json'
POLICY_SHA = 'd9fe7855067aa55328ffd9ec227a542780eea9d1953bab959da60a49024df17c'
CONFIG = {
    'expression_snapshot_v1': ('run_expression_snapshot_v1', 1048576, 90, 120),
    'cytoplasmic_encoding_v1': ('run_cytoplasmic_encoding_v1', 3145728, 120, 150),
}

def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'scripts'/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def budget_forecast(policy, phase, *, code, project, free, memory, private, private_cap, prelaunch=False):
    cap = policy['open_phases'][phase]['maximum_complete_project_bytes']
    other = sum(p['remaining_bytes'] for n, p in policy['open_phases'].items() if n != phase)
    future = cap-code+other+policy['reserved_future_output_bytes']
    # Both fresh caches are reserved. Credit only bytes already present in
    # this job's cache; other jobs' allowances remain conservative reserves.
    private_future = sum(policy['new_private_caches'].values())-private
    if min(code, project, free, memory, private) < 0 or code > cap or private > private_cap:
        raise ValueError('Source phase or private cache cap')
    if project+future >= policy['maximum_project_path_visible_bytes']:
        raise ValueError('Project path-visible cap')
    if free-future-private_future < policy['minimum_filesystem_free_bytes']:
        raise ValueError('Filesystem free floor')
    if memory < (7 if prelaunch else 6)*1024**3:
        raise ValueError('Available-memory floor')
    return {'remaining_project_bytes': future, 'remaining_private_bytes': private_future}

def supervise(watchdog, command, log, child_wall, probe):
    # The existing watchdog cleans up owned children in its finally block.
    # Preserve its setup/I/O exception in the same bounded exit receipt.
    try:
        return watchdog.supervised(command, log, wall_seconds=child_wall, grace_seconds=5, probe=probe, log_cap=8192)
    except Exception as error:
        return {'passed': False, 'supervisor_error': type(error).__name__+': '+str(error),
                'owned_descendants_remaining_at_exit': watchdog.owned_descendants()}

def launch(phase, protocol, expected):
    worker_name, private_cap, child_wall, whole_wall = CONFIG[phase]
    worker, watchdog = load(worker_name), load('supervise_lm_payloads')
    protocol = Path(protocol)
    plan = json.loads(protocol.read_text())
    worker.require_plan(plan)
    worker.authenticate(plan)
    if worker.digest(protocol) != expected or worker.digest(ROOT/POLICY) != POLICY_SHA:
        raise ValueError('Protocol/policy pin changed')
    approvals = tuple('results/'+phase.replace('_v1', '')+'_'+kind+'_v1.json'
                      for kind in ('root_review', 'prelaunch_review'))
    if set(plan['approval_sha256']) != set(approvals):
        raise ValueError('Both registered approvals required')
    private = Path('/home/ubuntu/.cache/vhcell-'+phase.replace('_', '-'))
    if plan['private_journal'] != {'path': str(private), 'maximum_bytes': private_cap}:
        raise ValueError('Exact private journal contract required')
    limits = plan['limits']
    if (limits['CPU_seconds'] != 60 or limits['RSS_bytes'] != 536870912
            or limits['child_wall_seconds'] != child_wall or limits['whole_wall_seconds'] != whole_wall):
        raise ValueError('Exact CPU/memory/wall envelope required')
    output = ROOT/('runs/'+phase)
    if plan['run_directory'] != str(output.relative_to(ROOT)):
        raise ValueError('Canonical output directory required')
    record, log, ended = (ROOT/('runs/'+phase+suffix) for suffix in ('_launch.json', '.log', '_exit.json'))
    if any(p.exists() or p.is_symlink() for p in (output, record, log, ended, private)):
        raise ValueError('Fresh run paths required')
    os.umask(0o077)
    os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    peak, last, snapshot = [0], [0.], {}

    def authenticate():
        worker.authenticate(plan)
        if worker.digest(protocol) != expected or worker.digest(ROOT/POLICY) != POLICY_SHA:
            raise ValueError('Frozen protocol or policy changed')
        for name, checksum in plan['approval_sha256'].items():
            if worker.digest(ROOT/name) != checksum or json.loads((ROOT/name).read_text())['passed'] is not True:
                raise ValueError('Passed approval changed')

    def probe(prelaunch=False, force=False):
        rss = 0
        for pid in [os.getpid(), *[p['pid'] for p in watchdog.owned_descendants()]]:
            try:
                rss += int((Path('/proc')/str(pid)/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (FileNotFoundError, ProcessLookupError):
                pass
        peak[0] = max(peak[0], rss)
        if rss > limits['RSS_bytes']:
            raise ValueError('Owned aggregate RSS cap')
        if not force and time.monotonic()-last[0] < .5:
            return
        authenticate()
        paths = [private, *private.rglob('*')] if private.exists() else []
        for path in paths:
            stat = path.lstat()
            if (path.is_symlink() or stat.st_uid != 1000
                    or stat.st_mode & 0o777 != (0o700 if path.is_dir() else 0o600)
                    or (path.is_file() and stat.st_nlink != 1)):
                raise ValueError('Private cache identity/mode')
        used = max(sum(p.stat().st_size for p in paths), sum(p.stat().st_blocks*512 for p in paths))
        code = sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())
        project = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
        free = shutil.disk_usage(ROOT).free
        memory = next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
        policy = json.loads((ROOT/POLICY).read_text())
        future = budget_forecast(policy, phase, code=code, project=project, free=free,
                                 memory=memory, private=used, private_cap=private_cap, prelaunch=prelaunch)
        snapshot.clear()
        snapshot.update(code_bytes=code, project_bytes=project, root_free_bytes=free,
                        MemAvailable_bytes=memory, private_bytes=used, **future)
        last[0] = time.monotonic()

    probe(prelaunch=True, force=True)
    command = [str(ROOT/'.venv/bin/python'), '-B', str(ROOT/'scripts/run_python.py'), '-B',
               str(ROOT/'scripts'/(worker_name+'.py')), '--run', str(protocol), '--sha256', expected]
    with record.open('x') as stream:
        json.dump({'command': command, 'protocol_sha256': expected, 'approval_sha256': plan['approval_sha256'],
                   'resources_before': snapshot, 'resource_admission': True,
                   'new_biological_trajectory_or_LP': False}, stream, separators=(',', ':'))
        stream.write('\n')
    result = supervise(watchdog, command, log, child_wall, probe)
    try:
        probe(force=True)
        summary = output/'summary.json'
        if json.loads(summary.read_text())['passed'] is not True:
            raise ValueError('Source audit worker failed')
        result.update(all_input_pins_unchanged=True, summary_sha256=worker.digest(summary))
    except Exception as error:
        result.update(passed=False, integrity_or_assessment_error=type(error).__name__+': '+str(error))
    result.update(protocol_sha256=expected, approval_sha256=plan['approval_sha256'],
                  launch_sha256=worker.digest(record), resources_after=snapshot, aggregate_RSS_peak_bytes=peak[0])
    body = (json.dumps(result, separators=(',', ':'), allow_nan=False)+'\n').encode()
    spent = sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())
    if len(body) > 8192 or spent+len(body) > plan['maximum_code_bytes']:
        raise ValueError('Bounded exit receipt; private evidence retained')
    with ended.open('xb') as stream:
        stream.write(body)
    print(json.dumps({'passed': result['passed'], 'exit_sha256': worker.digest(ended)}))
    return int(not result['passed'])

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=CONFIG, required=True)
    parser.add_argument('--protocol', required=True)
    parser.add_argument('--sha256', required=True)
    arguments = parser.parse_args()
    raise SystemExit(launch(arguments.phase, arguments.protocol, arguments.sha256))

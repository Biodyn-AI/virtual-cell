"""Fresh tighter-tolerance wrapper; immutable V1 helpers receive explicit inputs.

V1's failed trajectory is never opened or used as an initializer. All reused
functions remain in their original namespace; no globals are rebound.
"""
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import resource
import runpy
import shutil
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PHASE = 'glycolysis_minute_reference_v2'
SELF = 'scripts/run_glycolysis_minute_reference_v2.py'
CORE = 'src/vhcell/glycolysis_minute_reference_v1.py'
CORE_SHA = 'a133f2634ddd0eb241efc542b1d20b9879189f399f9273f9499e7a3922652653'
OLD_RUNNER = 'scripts/run_glycolysis_minute_reference_v1.py'
OLD_RUNNER_SHA = 'c55c71c59e61746f959bd4203ee724168d1e7dda82e0d465862f6ab5e2c9ee9a'
OLD_RESULT = 'results/glycolysis_minute_reference_v1.json'
OLD_REVIEW = 'results/glycolysis_minute_reference_saved_review_v1.json'
OLD_CLOSURE = 'results/glycolysis_minute_reference_preservation_v1.json'
OLD_RAW = 'runs/glycolysis_minute_reference_v1/raw.npz'
OLD_RAW_BYTES = 50760  # Sealed V1 ledger size; never refreshed from that file.
OLD_PLAN = 'models/glycolysis_minute_reference_v1.json'
AUTHOR_FILES = (SELF, 'tests/test_glycolysis_minute_driver_v2.py', 'docs/GLYCOLYSIS_MINUTE_REFERENCE_V2_PLAN.md')
ROOT_PRODUCER = 'code_history/review_glycolysis_minute_root_v2.py'
SAVED_PRODUCER = 'code_history/review_glycolysis_minute_saved_v2.py'
DRAFT = 'models/glycolysis_minute_reference_draft_v2.json'
FINAL = 'models/glycolysis_minute_reference_v2.json'
ROOT_REVIEW = 'results/glycolysis_minute_reference_root_review_v2.json'
PEER_REVIEW = 'results/glycolysis_minute_reference_prelaunch_review_v2.json'
RESULT = 'results/glycolysis_minute_reference_v2.json'
SAVED_REVIEW = 'results/glycolysis_minute_reference_saved_review_v2.json'
RAW = 'runs/glycolysis_minute_reference_v2/raw.npz'
LAUNCH = 'runs/glycolysis_minute_reference_v2_launch.json'
EXIT = 'runs/glycolysis_minute_reference_v2_exit.json'
LOG = 'runs/glycolysis_minute_reference_v2.log'
CLOSURE = 'results/glycolysis_minute_reference_preservation_v2.json'
POLICY = 'results/resource_budget_phase_v98.json'
INTAKE = 'results/glycolysis_source_intake_v1.json'
STATIC = 'results/glycolysis_source_static_review_v1.json'
SOURCE_CLOSURE = 'results/glycolysis_source_preservation_v1.json'
ENVIRONMENT = 'results/ampk_cpu_runtime_metadata_v2.json'
OVERLAY = 'results/ampk_cpu_runtime_solver_overlay_v1.json'
SUPERVISOR = 'scripts/supervise_lm_payloads.py'
PYTHON_LAUNCHER = 'scripts/run_python.py'
FIXED_PINS = {
    POLICY: 'e7d1d6e53398b241cf2e766d178e29f57a79bef33e79ffcd9215fa4bbc65ae4e',
    INTAKE: '5f6118a5d86567701297917de33f4cf03d3afcc772d16a97db2649148cedf78e',
    STATIC: '2cf6fcf1c58adb81e52b7a6eabaf399ff17f355ff7d8d7c1e187e568bc3e49a0',
    SOURCE_CLOSURE: 'd1ee5e497a35e8d7a65c4ca664f058ab81f3a29c9635c836f0b4037a38868cbb',
    'requirements.lock.txt': '094803b638d67ff6f87d61eaf86d5785fd2d35d2582f1fbd7aa300145a355f14',
    SUPERVISOR: '2aea1271da05b53ce41f650bdd119052041448466da5b7238a1488868e96009d',
    PYTHON_LAUNCHER: 'a312ad7d1c7007674ed77b3566881ad4ece5d87fc52a43ceec45ea78bc037372',
    ENVIRONMENT: 'f33af6b28dff43ad82930053eeed04459180a6ecd7216f9857a2f54ace176e67',
    OVERLAY: '7863f5cbe721811bcbbf10f981acb7f3a2b774cc0f60de52529b75726208ff9c',
    CORE: CORE_SHA,
    'tests/test_glycolysis_minute_reference_v1.py': '4c6099991b1f7277a334df859e65c14836dbe58cee2ef92b27ecb8a3ed0e8ef1',
    'docs/GLYCOLYSIS_MINUTE_REFERENCE_V1_PLAN.md': '01161c46f97a1841b2d3cfed4b918cdda10badee769bb083278268ad594c882d',
    OLD_RUNNER: OLD_RUNNER_SHA,
    OLD_RESULT: '953309abb364a88d53e4ddf7fa1e99b5475020eba47caef3f0fb86005746eda0',
    OLD_REVIEW: 'be6fc76c85afbd003a897e6765334512a58e93b1149a074df1025d149f0e5cb7',
    OLD_CLOSURE: '5b190b583c5af159d71020c8a8d65854b5eeef84fe28d0c0c922ae032ce22a90',
}
INPUTS = (*FIXED_PINS, *AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER)
PHASE_FILES = (*AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER, DRAFT, FINAL,
    ROOT_REVIEW, PEER_REVIEW, RESULT, SAVED_REVIEW, RAW, LAUNCH, EXIT, LOG, CLOSURE)
RESULT_CAP = 65536
ARTIFACT_CAP = 131072
LIMITS = {'CPU_seconds': 60, 'whole_wall_seconds': 120, 'RSS_bytes': 536870912,
    'prelaunch_MemAvailable_bytes': 7516192768, 'live_MemAvailable_bytes': 6442450944,
    'CPU_affinity': [0], 'core_limit': 0}
PROTOCOL = {'method': 'BDF', 'first_step_minutes': 1e-8, 'baseline_minutes': 100.,
    'branch_minutes': 100., 'baseline_saved_points': 20, 'branch_saved_points': 40,
    'grid': 'zero_then_geomspace_1e-5_to_100', 'ATPase_multiplier': 2.,
    'tolerances': {'coarse': {'rtol': 1e-10, 'atol': 1e-13},
                   'fine': {'rtol': 1e-12, 'atol': 1e-15}}}
CRITERIA = {'state_absolute_M': 1e-10, 'state_relative': 1e-5,
    'rate_absolute_M_per_min': 1e-9, 'rate_relative': 1e-4,
    'pool_absolute_M': 1e-10, 'pool_relative': 1e-7,
    'identity_absolute_M_per_min': 1e-12, 'identity_relative_gross': 1e-10,
    'state_floor_M': 0.0}
HELPER_NAMES = ('ArrayJournal', 'solve_segment', 'scaled_difference', 'assess',
    'numerical_modules', 'load_core', 'source_evidence', 'shared_metadata', 'verify_libraries')
GUARD_NAMES = ('PROTOCOL', 'CRITERIA', 'LIMITS', 'ARTIFACT_CAP', 'CORE_SHA')



def need(condition, code):
    if not condition:
        raise ValueError(code)


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False) + '\n').encode()


def contract_digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(65536), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def public_identity(name, checksum, size=None):
    relative = Path(name)
    path = ROOT / relative
    need(not relative.is_absolute() and '..' not in relative.parts and path.resolve() == path
        and path.is_file() and not path.is_symlink() and digest(path) == checksum
        and (size is None or path.stat().st_size == size), 'PUBLIC_PIN:' + name)


def history_verdict(source, review, closure):
    """Bind public failure evidence; the old NPZ stays completely unopened."""
    need(source.get('passed') is False and source.get('assessment', {}).get('passed') is False
        and source.get('failure', {}).get('message') == 'NUMERICAL_CRITERIA'
        and review.get('passed') is True and review.get('source_stage_passed') is False
        and review.get('complete_protocol_replayed') is True
        and review.get('numerical_criteria_passed') is False
        and review.get('published_state_columns') == review.get('published_rate_columns') == 200
        and review.get('result_sha256') == FIXED_PINS[OLD_RESULT]
        and closure.get('preservation_passed') is True
        and closure.get('source_stage_passed') is False
        and closure.get('independent_replay_passed') is True
        and closure.get('complete_protocol_replayed') is True
        and closure.get('numerical_criteria_passed') is False, 'FAILED_V1_NOT_PROMOTED')
    raw = source.get('raw_artifact')
    need(type(raw) is dict and set(raw) == {'path', 'bytes', 'sha256'} and raw['path'] == OLD_RAW
        and type(raw['bytes']) is int and raw['bytes'] == OLD_RAW_BYTES
        and encoded(closure['entries'].get(OLD_RAW)) == encoded({key: raw[key] for key in ('bytes', 'sha256')})
        and review.get('raw_sha256') == raw['sha256'], 'OPAQUE_V1_RAW_DESCRIPTOR_LINKAGE')
    return {'source_stage_passed': False, 'independent_replay_passed': True,
        'complete_protocol_replayed': True, 'numerical_criteria_passed': False,
        'preservation_passed': True, 'result_sha256': FIXED_PINS[OLD_RESULT],
        'review_sha256': FIXED_PINS[OLD_REVIEW], 'closure_sha256': FIXED_PINS[OLD_CLOSURE],
        'raw_trajectory_opened': False, 'warm_start_from_V1': False}


def history_evidence():
    for name in (OLD_RESULT, OLD_REVIEW, OLD_CLOSURE):
        public_identity(name, FIXED_PINS[name])
    source, review, closure = (read(ROOT / name) for name in (OLD_RESULT, OLD_REVIEW, OLD_CLOSURE))
    evidence = history_verdict(source, review, closure)
    for name, identity in closure['entries'].items():
        if name == OLD_RAW:
            continue  # Deliberately no stat, hash, open, decode or warm start.
        public_identity(name, identity['sha256'], identity['bytes'])
    old_plan = read(ROOT / OLD_PLAN)
    need(old_plan.get('status') == 'FROZEN'
        and source['protocol_sha256'] == review['protocol_sha256'] == digest(ROOT / OLD_PLAN), 'FAILED_V1_FROZEN_PROTOCOL')
    for field in ('input_sha256', 'approval_sha256'):
        need(OLD_RAW not in old_plan[field], 'OLD_TRAJECTORY_IS_NOT_AN_INPUT')
        for name, checksum in old_plan[field].items():
            public_identity(name, checksum)
    for name, checksum in review['monitor_sha256'].items():
        need(closure['entries'][name]['sha256'] == checksum, 'FAILED_V1_MONITOR_LINKAGE')
    need(review['producer_sha256'] == old_plan['input_sha256']['code_history/review_glycolysis_minute_saved_v1.py'],
        'FAILED_V1_REVIEW_PRODUCER')
    return evidence


def guard_helpers(namespace):
    """Check the immutable globals read by the selected argument-bearing helpers."""
    need(encoded(namespace['LIMITS']) == encoded(LIMITS)
        and encoded(namespace['CRITERIA']) == encoded(CRITERIA)
        and namespace['ARTIFACT_CAP'] == ARTIFACT_CAP and namespace['CORE_SHA'] == CORE_SHA,
        'UNCHANGED_HELPER_SCIENCE_AND_LIMITS')
    prior = namespace['PROTOCOL']
    need(encoded({key: value for key, value in prior.items() if key != 'tolerances'})
        == encoded({key: value for key, value in PROTOCOL.items() if key != 'tolerances'})
        and encoded(prior['tolerances']) == encoded({'coarse': {'rtol': 1e-8, 'atol': 1e-11},
            'fine': {'rtol': 1e-10, 'atol': 1e-13}})
        and encoded(PROTOCOL['tolerances']['coarse']) == encoded(prior['tolerances']['fine'])
        and all(callable(namespace[name]) for name in HELPER_NAMES), 'ONLY_TOLERANCE_PAIR_CHANGED')


def helper_namespace():
    public_identity(POLICY, FIXED_PINS[POLICY])
    history_evidence()  # Public failed-history gate precedes every helper import.
    public_identity(OLD_RUNNER, OLD_RUNNER_SHA)
    namespace = runpy.run_path(str(ROOT / OLD_RUNNER), run_name='held_glycolysis_v1_pure_helpers')
    guard_helpers(namespace)
    # A fresh selection dictionary never changes the old function globals.
    return {name: namespace[name] for name in (*HELPER_NAMES, *GUARD_NAMES)}


def source_evidence():
    return helper_namespace()['source_evidence']()


def shared_metadata():
    return helper_namespace()['shared_metadata']()


def contracts():
    held = helper_namespace()
    core = held['load_core']()
    return {'schema': 'glycolysis_minute_reference_contract_v2', 'source': held['source_evidence'](),
        'state_order': list(core.STATE_NAMES), 'rate_order': list(core.RATE_NAMES),
        'nominal_parameters': core.nominal_parameters(), 'nominal_initial_state': core.nominal_initial_state(),
        'stoichiometry': [list(row) for row in core.STOICHIOMETRY],
        'concentrations': 'M', 'rates': 'M/min', 'direct_capacities': 'M/min',
        'seconds_wrapper': 'complete_RHS_divided_by_60', 'protocol': PROTOCOL, 'criteria': CRITERIA,
        'read_only_reuse': held['shared_metadata'](), 'nominal_model_evaluated_during_metadata': False,
        'steady_state_assumed': False, 'Julia_or_paper_numerical_parity_claimed': False,
        'MCF10A_transfer': False, 'reporter_calibration': False, 'birth_demand_join': False,
        'new_HTTP_or_private_bytes': 0, 'clipping': False, 'prior_failed_V1': history_evidence()}


def authenticate(plan, libraries=True):
    need(set(plan['input_sha256']) == set(INPUTS)
        and all(plan['input_sha256'][name] == checksum for name, checksum in FIXED_PINS.items()), 'EXACT_V2_INPUT_PATHS')
    for name, checksum in plan['input_sha256'].items():
        public_identity(name, checksum)
    held = helper_namespace()
    held['source_evidence']()
    if libraries:
        held['verify_libraries'](held['shared_metadata']())


def profile_contract():
    return {'schema': PHASE, 'maximum_code_bytes': 524288, 'maximum_result_bytes': RESULT_CAP,
        'maximum_artifact_bytes': ARTIFACT_CAP, 'independent_saved_review_maximum_bytes': 81920,
        'maximum_author_bytes': 81920, 'maximum_profiles_bytes': 24576,
        'result_path': RESULT, 'raw_path': RAW, 'phase_files': list(PHASE_FILES),
        'limits': LIMITS, 'protocol': PROTOCOL, 'criteria': CRITERIA,
        'metadata_contract_sha256': contract_digest(contracts()),
        'new_private_bytes': 0, 'new_HTTP_requests': 0}


def require_plan(plan, frozen=True):
    expected = profile_contract()
    need(all(encoded(plan.get(key)) == encoded(value) for key, value in expected.items())
        and plan.get('status') == ('FROZEN' if frozen else 'DRAFT')
        and set(plan.get('input_sha256', {})) == set(INPUTS)
        and all(plan['input_sha256'][name] == checksum for name, checksum in FIXED_PINS.items()), 'EXACT_PLAN')
    if frozen:
        need(set(plan.get('approval_sha256', {})) == {ROOT_REVIEW, PEER_REVIEW}, 'EXACT_APPROVAL_PATHS')


def verify_approvals(plan):
    for name, checksum in plan['approval_sha256'].items():
        public_identity(name, checksum)
    root = read(ROOT / ROOT_REVIEW)
    peer = read(ROOT / PEER_REVIEW)
    need(root['passed'] is True and peer['passed'] is True
        and root['peer_sha256'] == plan['approval_sha256'][PEER_REVIEW]
        and root['producer_sha256'] == plan['input_sha256'][ROOT_PRODUCER]
        and root['draft_sha256'] == peer['draft_sha256'], 'ROOT_AND_PEER_BINDINGS')
    public_identity(DRAFT, root['draft_sha256'])


def project_bytes():
    """Count the closed V1 trajectory by sealed size, without touching its path."""
    total = OLD_RAW_BYTES
    for directory, _, names in os.walk(ROOT):
        for name in names:
            path = Path(directory) / name
            if path == ROOT / OLD_RAW:
                continue
            if path.is_file():
                total += path.stat().st_size
    return total


def resources(plan, extra=0, prelaunch=False):
    policy = read(ROOT / POLICY)
    phase = sum((ROOT / name).stat().st_size for name in PHASE_FILES if (ROOT / name).is_file()) + extra
    project = project_bytes() + extra
    remaining = max(0, 524288 - phase)
    remaining += sum(row['remaining_bytes'] for name, row in policy['open_phases'].items() if name != PHASE)
    remaining += policy['reserved_future_output_bytes']
    memory = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
        if line.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    need(phase <= 524288 and project + remaining < policy['maximum_project_path_visible_bytes']
        and shutil.disk_usage(ROOT).free - extra - remaining - sum(policy['new_private_caches'].values())
            >= policy['minimum_filesystem_free_bytes']
        and memory >= LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss * 1024 <= LIMITS['RSS_bytes']
        and usage.ru_utime + usage.ru_stime <= LIMITS['CPU_seconds'], 'RESOURCE_GATE')
    need(sum((ROOT / name).stat().st_size for name in AUTHOR_FILES) <= 81920, 'AUTHOR_CAP')
    need(sum((ROOT / name).stat().st_size for name in (DRAFT, FINAL, ROOT_REVIEW, PEER_REVIEW)
        if (ROOT / name).is_file()) <= 24576, 'PROFILE_CAP')
    if (ROOT / RAW).exists():
        need((ROOT / RAW).stat().st_size <= ARTIFACT_CAP, 'ARTIFACT_CAP')
    return {'phase_bytes': phase, 'project_bytes': project, 'reserved_remaining_bytes': remaining,
        'MemAvailable_bytes': memory, 'free_bytes': shutil.disk_usage(ROOT).free}


def failure_record(code, error):
    text = str(error).encode('utf-8', errors='replace')
    return {'code': code, 'exception_type': type(error).__name__,
        'message': text[:256].decode('utf-8', errors='ignore'), 'message_sha256': hashlib.sha256(text).hexdigest()}


def fail(record, code, error, field='failure'):
    diagnostic = failure_record(code, error)
    if field != 'failure':
        record[field] = diagnostic
    if record.get('failure') is None:
        record['failure'] = diagnostic
    record['passed'] = False


def bounded_result(record):
    payload = encoded(record)
    if len(payload) <= RESULT_CAP:
        return payload
    return encoded({'schema': PHASE + '_result', 'passed': False, 'failure': {'code': 'RESULT_CAP'},
        'prior_failure': record.get('failure'), 'protocol_sha256': record.get('protocol_sha256'),
        'input_sha256': record.get('input_sha256'), 'approval_sha256': record.get('approval_sha256'),
        'prior_failed_V1': record.get('prior_failed_V1'),
        'raw_artifact': record.get('raw_artifact'), 'complete_candidate_bytes': len(payload),
        'complete_candidate_sha256': hashlib.sha256(payload).hexdigest()})


def finalize_launch_wall(record, started, *, now=None):
    """Include post-child verification in the launcher's final timed verdict."""
    elapsed = (time.monotonic() if now is None else now) - started
    record['elapsed_seconds'] = elapsed
    if not 0 <= elapsed < LIMITS['whole_wall_seconds']:
        record['passed'] = False
        record['whole_wall_failure'] = failure_record('WHOLE_LAUNCH_WALL',
            ValueError('Whole launcher deadline includes final verification'))


def write_new(path, payload):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        need(stream.write(payload) == len(payload), 'COMPLETE_WRITE')
        stream.flush()
        os.fsync(stream.fileno())


def execute(np, solve, core, journal, record, runtime=None):
    held = helper_namespace() if runtime is None else runtime
    guard_helpers(held)
    parameters = core.nominal_parameters()
    initial = np.asarray([core.nominal_initial_state()[name] for name in core.STATE_NAMES], dtype=np.float64)
    baseline_grid = np.concatenate(([0.], np.geomspace(1e-5, 100., 19)))
    branch_grid = np.concatenate(([0.], np.geomspace(1e-5, 100., 39)))
    trajectories = {}
    journal.append({'initial': initial})
    for accuracy, tolerance in PROTOCOL['tolerances'].items():
        baseline = held['solve_segment'](np, solve, core, initial, parameters, accuracy + '_baseline', baseline_grid,
            tolerance, journal, record['segments'])
        endpoint = baseline.y[:, -1].copy()
        trajectories[accuracy + '_baseline'] = baseline.y
        for branch in ('control', 'step'):
            changed = dict(parameters)
            if branch == 'step':
                changed['ATPase_Vmax'] *= PROTOCOL['ATPase_multiplier']
            solution = held['solve_segment'](np, solve, core, endpoint, changed, accuracy + '_' + branch,
                branch_grid, tolerance, journal, record['segments'])
            trajectories[accuracy + '_' + branch] = solution.y
    return trajectories, initial, parameters


def run(protocol, expected_sha):
    started = time.monotonic()
    os.umask(0o077)
    os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    signal.alarm(120)
    need(Path(protocol).resolve() == ROOT / FINAL, 'FIXED_PROTOCOL_PATH')
    public_identity(FINAL, expected_sha)
    plan = read(protocol)
    require_plan(plan)
    authenticate(plan)
    verify_approvals(plan)
    resources(plan, prelaunch=True)
    need(not (ROOT / RESULT).exists() and not (ROOT / RAW).parent.exists(), 'FRESH_RUN_OUTPUTS')
    (ROOT / RAW).parent.mkdir(mode=0o700)
    record = {'schema': PHASE + '_result', 'passed': False, 'failure': None,
        'protocol_sha256': expected_sha, 'metadata_contract_sha256': plan['metadata_contract_sha256'],
        'input_sha256': plan['input_sha256'], 'approval_sha256': plan['approval_sha256'], 'segments': [],
        'new_private_bytes': 0, 'new_HTTP_calls': 0, 'Julia_calls': 0, 'MCF10A_transfer': False,
        'paper_numerical_reproduction': False, 'reporter_calibration': False, 'clipping': False,
        'steady_state_claimed': False, 'birth_demand_join': False,
        'prior_failed_V1': history_evidence()}
    try:
        held = helper_namespace()
        core = held['load_core']()
        np, scipy, solve = held['numerical_modules'](shared_metadata())
        record['numerical_versions'] = {'numpy': np.__version__, 'scipy': scipy.__version__}
        record['numerical_module_origins'] = {'numpy': np.__file__, 'scipy': scipy.__file__}
        journal = held['ArrayJournal'](np, ROOT / RAW, maximum_bytes=ARTIFACT_CAP)
        trajectories, initial, parameters = execute(np, solve, core, journal, record, runtime=held)
        record['assessment'] = held['assess'](np, core, trajectories, initial, parameters, ROOT / RAW)
        need(record['assessment']['passed'], 'NUMERICAL_CRITERIA')
        record['passed'] = True
    except Exception as error:
        fail(record, 'KINETIC_RUN_FAILURE', error)
    if (ROOT / RAW).is_file():
        record['raw_artifact'] = {'path': RAW, 'bytes': (ROOT / RAW).stat().st_size, 'sha256': digest(ROOT / RAW)}
    try:
        authenticate(plan)
        verify_approvals(plan)
        public_identity(FINAL, expected_sha)
        resources(plan)
        need(time.monotonic() - started < 120, 'WHOLE_WORKER_WALL')
        record['all_input_pins_unchanged_after'] = True
    except Exception as error:
        fail(record, 'FINAL_CHECK_FAILURE', error, field='final_check_failure')
    record['elapsed_seconds'] = time.monotonic() - started
    payload = bounded_result(record)
    need(len(payload) <= RESULT_CAP, 'BOUNDED_RESULT_CAP')
    write_new(ROOT / RESULT, payload)
    print(json.dumps({'passed': read(ROOT / RESULT)['passed'], 'result_sha256': digest(ROOT / RESULT)}))
    return int(not read(ROOT / RESULT)['passed'])


def launch(protocol, expected_sha):
    """Reuse the held owned-descendant watchdog, with lightweight live probes."""
    started = time.monotonic()
    os.umask(0o077)
    os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    public_identity(FINAL, expected_sha)
    plan = read(protocol)
    require_plan(plan)
    authenticate(plan)
    verify_approvals(plan)
    resources(plan, prelaunch=True)
    need(not any((ROOT / name).exists() or (ROOT / name).is_symlink()
        for name in (LAUNCH, EXIT, LOG, RESULT)) and not (ROOT / RAW).parent.exists(), 'FRESH_LAUNCH_PATHS')
    public_identity(SUPERVISOR, FIXED_PINS[SUPERVISOR])
    helper = runpy.run_path(str(ROOT / SUPERVISOR), run_name='held_glycolysis_watchdog')
    peak = [0]
    last = [0.]
    snapshot = [{}]

    def probe():
        owned = [os.getpid()] + [row['pid'] for row in helper['owned_descendants']()]
        rss = 0
        ticks = 0
        for pid in owned:
            try:
                path = Path('/proc') / str(pid)
                rss += int((path / 'statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
                fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
                ticks += int(fields[11]) + int(fields[12])
            except (FileNotFoundError, ProcessLookupError):
                pass
        peak[0] = max(peak[0], rss)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = ticks / os.sysconf('SC_CLK_TCK') + children.ru_utime + children.ru_stime
        need(rss <= LIMITS['RSS_bytes'] and cpu <= 60, 'OWNED_AGGREGATE_RESOURCE_CAP')
        now = time.monotonic()
        if now - last[0] >= .5:
            snapshot[0] = resources(plan)
            public_identity(FINAL, expected_sha)
            public_identity(POLICY, FIXED_PINS[POLICY])
            snapshot[0].update(owned_CPU_seconds=cpu, owned_RSS_bytes=rss)
            last[0] = now

    command = [sys.executable, '-S', '-B', str(ROOT / PYTHON_LAUNCHER), '-S', '-B',
        str(ROOT / SELF), '--run', expected_sha]
    write_new(ROOT / LAUNCH, encoded({'schema': 'glycolysis_minute_reference_launch_v2', 'protocol_sha256': expected_sha,
        'command': command, 'limits': LIMITS, 'launcher_sha256': FIXED_PINS[PYTHON_LAUNCHER]}))
    try:
        result = helper['supervised'](command, ROOT / LOG,
            wall_seconds=max(1, 120 - (time.monotonic() - started)), grace_seconds=5,
            probe=probe, log_cap=8192)
    except Exception as error:
        result = {'passed': False, 'supervision_failure': failure_record('SUPERVISION_FAILURE', error)}
    try:
        authenticate(plan)
        verify_approvals(plan)
        probe()
        need((ROOT / RESULT).is_file() and read(ROOT / RESULT)['passed'] is True, 'WORKER_DID_NOT_PASS')
        result['result_sha256'] = digest(ROOT / RESULT)
        result['all_input_pins_unchanged_after'] = True
    except Exception as error:
        result['passed'] = False
        result['final_check_failure'] = failure_record('LAUNCH_FINAL_CHECK', error)
    result.update(schema='glycolysis_minute_reference_exit_v2', protocol_sha256=expected_sha, launch_sha256=digest(ROOT / LAUNCH),
        aggregate_RSS_peak_bytes=peak[0], resources_after=snapshot[0],
        remaining_owned_descendants=helper['owned_descendants']())
    finalize_launch_wall(result, started)
    payload = encoded(result)
    need(len(payload) <= 8192, 'EXIT_CAP')
    write_new(ROOT / EXIT, payload)
    print(json.dumps({'passed': result['passed'], 'exit_sha256': digest(ROOT / EXIT)}))
    return int(not result['passed'])


if __name__ == '__main__':
    need(len(sys.argv) == 3 and sys.argv[1] in ('--run', '--launch'), 'FROZEN_RUN_OR_LAUNCH_SHA_REQUIRED')
    function = run if sys.argv[1] == '--run' else launch
    raise SystemExit(function(ROOT / FINAL, sys.argv[2]))

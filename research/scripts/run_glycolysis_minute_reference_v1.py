"""Frozen, once-only numerical runner for a new conditional minute reference.

Imports are lazy. Preparing a public contract never evaluates nominal kinetics.
Returned solver arrays are checkpointed before their scientific assessment.
"""
import base64
import csv
import hashlib
import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import resource
import runpy
import shutil
import signal
import sys
import sysconfig
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PHASE = 'glycolysis_minute_reference_v1'
SELF = 'scripts/run_glycolysis_minute_reference_v1.py'
CORE = 'src/vhcell/glycolysis_minute_reference_v1.py'
CORE_SHA = 'a133f2634ddd0eb241efc542b1d20b9879189f399f9273f9499e7a3922652653'
AUTHOR_FILES = (CORE, 'tests/test_glycolysis_minute_reference_v1.py',
    'docs/GLYCOLYSIS_MINUTE_REFERENCE_V1_PLAN.md', SELF,
    'tests/test_glycolysis_minute_driver_v1.py')
ROOT_PRODUCER = 'code_history/review_glycolysis_minute_root_v1.py'
SAVED_PRODUCER = 'code_history/review_glycolysis_minute_saved_v1.py'
DRAFT = 'models/glycolysis_minute_reference_draft_v1.json'
FINAL = 'models/glycolysis_minute_reference_v1.json'
ROOT_REVIEW = 'results/glycolysis_minute_reference_root_review_v1.json'
PEER_REVIEW = 'results/glycolysis_minute_reference_prelaunch_review_v1.json'
RESULT = 'results/glycolysis_minute_reference_v1.json'
SAVED_REVIEW = 'results/glycolysis_minute_reference_saved_review_v1.json'
RAW = 'runs/glycolysis_minute_reference_v1/raw.npz'
LAUNCH = 'runs/glycolysis_minute_reference_v1_launch.json'
EXIT = 'runs/glycolysis_minute_reference_v1_exit.json'
LOG = 'runs/glycolysis_minute_reference_v1.log'
CLOSURE = 'results/glycolysis_minute_reference_preservation_v1.json'
POLICY = 'results/resource_budget_phase_v94.json'
INTAKE = 'results/glycolysis_source_intake_v1.json'
STATIC = 'results/glycolysis_source_static_review_v1.json'
SOURCE_CLOSURE = 'results/glycolysis_source_preservation_v1.json'
ENVIRONMENT = 'results/ampk_cpu_runtime_metadata_v2.json'
OVERLAY = 'results/ampk_cpu_runtime_solver_overlay_v1.json'
SUPERVISOR = 'scripts/supervise_lm_payloads.py'
PYTHON_LAUNCHER = 'scripts/run_python.py'
FIXED_PINS = {
    POLICY: '4a860bc29888d80f1753a94687d2e53dd0bd59d6df455a2b74e2f90850a2fe65',
    INTAKE: '5f6118a5d86567701297917de33f4cf03d3afcc772d16a97db2649148cedf78e',
    STATIC: '2cf6fcf1c58adb81e52b7a6eabaf399ff17f355ff7d8d7c1e187e568bc3e49a0',
    SOURCE_CLOSURE: 'd1ee5e497a35e8d7a65c4ca664f058ab81f3a29c9635c836f0b4037a38868cbb',
    'requirements.lock.txt': '094803b638d67ff6f87d61eaf86d5785fd2d35d2582f1fbd7aa300145a355f14',
    SUPERVISOR: '2aea1271da05b53ce41f650bdd119052041448466da5b7238a1488868e96009d',
    PYTHON_LAUNCHER: 'a312ad7d1c7007674ed77b3566881ad4ece5d87fc52a43ceec45ea78bc037372',
    ENVIRONMENT: 'f33af6b28dff43ad82930053eeed04459180a6ecd7216f9857a2f54ace176e67',
    OVERLAY: '7863f5cbe721811bcbbf10f981acb7f3a2b774cc0f60de52529b75726208ff9c',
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
    'tolerances': {'coarse': {'rtol': 1e-8, 'atol': 1e-11},
                   'fine': {'rtol': 1e-10, 'atol': 1e-13}}}
CRITERIA = {'state_absolute_M': 1e-10, 'state_relative': 1e-5,
    'rate_absolute_M_per_min': 1e-9, 'rate_relative': 1e-4,
    'pool_absolute_M': 1e-10, 'pool_relative': 1e-7,
    'identity_absolute_M_per_min': 1e-12, 'identity_relative_gross': 1e-10,
    'state_floor_M': 0.0}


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


def load_core():
    public_identity(CORE, CORE_SHA)
    spec = importlib.util.spec_from_file_location('held_glycolysis_minute_core', ROOT / CORE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_evidence():
    for name, checksum in FIXED_PINS.items():
        public_identity(name, checksum)
    intake = read(ROOT / INTAKE)
    review = read(ROOT / STATIC)
    closure = read(ROOT / SOURCE_CLOSURE)
    need(intake['passed'] is True and review['passed'] is True
        and closure['preservation_passed'] is True and closure['independent_static_review_passed'] is True
        and intake['commit'] == 'e057445745be9e440c2d790c02a65b86f1048f18'
        and len(intake['entries']) == 10 and intake['source_bytes'] == 85843
        and review['source_intake_sha256'] == FIXED_PINS[INTAKE], 'STATIC_SOURCE_CHAIN')
    for name, identity in closure['entries'].items():
        public_identity(name, identity['sha256'], identity['bytes'])
    for name, identity in intake['entries'].items():
        public_identity(name, identity['sha256'], identity['bytes'])
    return {'source_commit': intake['commit'], 'source_files': 10, 'source_bytes': 85843,
        'source_intake_sha256': FIXED_PINS[INTAKE], 'source_static_review_sha256': FIXED_PINS[STATIC],
        'prior_physical_clock_adopted': False, 'native_paper_identity_established': False}


def shared_metadata():
    for name in (ENVIRONMENT, OVERLAY):
        public_identity(name, FIXED_PINS[name])
    metadata = read(ROOT / ENVIRONMENT)
    need(read(ROOT / OVERLAY)['base_receipt_sha256'] == FIXED_PINS[ENVIRONMENT], 'LIBRARY_OVERLAY_PARENT')
    packages = {name: metadata['packages'][name] for name in ('numpy', 'scipy')}
    need([packages[name]['version'] for name in packages] == ['2.4.6', '1.17.1']
        and all(row['mode'] == 'existing_read_only' for row in packages.values()), 'EXACT_TWO_LIBRARIES')
    return packages


def verify_libraries(packages):
    """Authenticate only two already-present distributions, never install/copy."""
    overlay = read(ROOT / OVERLAY)['read_only_reuse_verification']
    for name, row in packages.items():
        info = Path(row['dist_info'])
        need(digest(info / 'METADATA') == row['metadata_sha256']
            and digest(info / 'RECORD') == row['record_sha256'], 'LIBRARY_METADATA:' + name)
        aggregate = hashlib.sha256()
        count = total = 0
        unhashed = []
        for relative, checksum, size in csv.reader((info / 'RECORD').read_text().splitlines()):
            if not checksum:
                unhashed.append(relative)
                continue
            path = Path(row['site_root']) / relative
            raw_digest = bytes.fromhex(digest(path))
            need(checksum == 'sha256=' + base64.urlsafe_b64encode(raw_digest).rstrip(b'=').decode()
                and str(path.stat().st_size) == size, 'LIBRARY_RECORD:' + name)
            aggregate.update(relative.encode() + b'\0' + raw_digest)
            count += 1
            total += path.stat().st_size
        expected = overlay[name]
        need(aggregate.hexdigest() == expected['ordered_path_sha256_aggregate']
            and count == expected['record_verified_files'] and total == expected['record_verified_bytes']
            and unhashed == expected['unhashed_record_entries'], 'LIBRARY_INVENTORY:' + name)


def contracts():
    core = load_core()
    return {'schema': 'glycolysis_minute_reference_contract_v1', 'source': source_evidence(),
        'state_order': list(core.STATE_NAMES), 'rate_order': list(core.RATE_NAMES),
        'nominal_parameters': core.nominal_parameters(), 'nominal_initial_state': core.nominal_initial_state(),
        'stoichiometry': [list(row) for row in core.STOICHIOMETRY],
        'concentrations': 'M', 'rates': 'M/min', 'direct_capacities': 'M/min',
        'seconds_wrapper': 'complete_RHS_divided_by_60', 'protocol': PROTOCOL, 'criteria': CRITERIA,
        'read_only_reuse': shared_metadata(), 'nominal_model_evaluated_during_metadata': False,
        'steady_state_assumed': False, 'Julia_or_paper_numerical_parity_claimed': False,
        'MCF10A_transfer': False, 'reporter_calibration': False, 'birth_demand_join': False,
        'new_HTTP_or_private_bytes': 0, 'clipping': False}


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


def authenticate(plan, libraries=True):
    need(set(plan['input_sha256']) == set(INPUTS), 'EXACT_INPUT_PATHS')
    for name, checksum in plan['input_sha256'].items():
        public_identity(name, checksum)
    source_evidence()
    if libraries:
        verify_libraries(shared_metadata())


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


def resources(plan, extra=0, prelaunch=False):
    policy = read(ROOT / POLICY)
    phase = sum((ROOT / name).stat().st_size for name in PHASE_FILES if (ROOT / name).is_file()) + extra
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file()) + extra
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


class ArrayJournal:
    """One append-only NPZ; each checkpoint closes and fsyncs before assessment."""
    def __init__(self, np, path, maximum_bytes=ARTIFACT_CAP):
        self.np, self.path, self.maximum_bytes = np, Path(path), maximum_bytes
        self.keys = set()
        with zipfile.ZipFile(self.path, 'x', compression=zipfile.ZIP_DEFLATED):
            pass

    def append(self, arrays):
        need(not (self.keys & set(arrays)) and all(name.replace('_', '').isalnum() for name in arrays),
            'JOURNAL_MEMBER_REPLACEMENT')
        need(self.path.is_file() and not self.path.is_symlink(), 'JOURNAL_IDENTITY')
        with zipfile.ZipFile(self.path, 'a', compression=zipfile.ZIP_DEFLATED) as archive:
            for name, value in arrays.items():
                buffer = io.BytesIO()
                self.np.save(buffer, self.np.asarray(value), allow_pickle=False)
                archive.writestr(name + '.npy', buffer.getvalue())
                self.keys.add(name)
        with self.path.open('rb') as stream:
            os.fsync(stream.fileno())
        need(self.path.stat().st_size <= self.maximum_bytes, 'ARTIFACT_CAP')


def solve_segment(np, solve, core, initial, parameters, label, grid, tolerance, journal, records):
    record = {'label': label, 'solver_returned': False, 'rate_columns': 0}
    records.append(record)
    def derivative(t, values):
        state = {name: float(value) for name, value in zip(core.STATE_NAMES, values)}
        derivatives = core.rhs_minutes(state, parameters)
        return [derivatives[name] for name in core.STATE_NAMES]
    result = solve(derivative, (0., float(grid[-1])), np.asarray(initial).copy(),
        method='BDF', first_step=PROTOCOL['first_step_minutes'], t_eval=grid, **tolerance)
    record.update(solver_returned=True, solver={'success': bool(result.success), 'message': str(result.message)[:256],
        'nfev': int(result.nfev), 'njev': int(result.njev), 'nlu': int(result.nlu)})
    # Persist all exposed states/times, including invalid or partial returns.
    journal.append({label + '_times': result.t, label + '_states': result.y})
    record['state_shape'] = list(np.asarray(result.y).shape)
    columns = []
    error = None
    if np.asarray(result.y).ndim == 2 and result.y.shape[0] == len(core.STATE_NAMES):
        for index in range(result.y.shape[1]):
            try:
                rates = core.rates({name: float(value) for name, value in zip(core.STATE_NAMES, result.y[:, index])}, parameters)
                columns.append([rates[name] for name in core.RATE_NAMES])
            except Exception as failure:
                error = failure
                break
    else:
        error = ValueError('RETURNED_STATE_SHAPE')
    rate_values = np.asarray(columns, dtype=np.float64).T if columns else np.empty((len(core.RATE_NAMES), 0))
    journal.append({label + '_rates': rate_values})
    record['rate_columns'] = len(columns)
    if error is not None:
        raise error
    need(result.success and result.y.shape == (len(core.STATE_NAMES), len(grid))
        and result.y.dtype == np.float64 and np.array_equal(result.t, grid)
        and np.isfinite(result.y).all() and (result.y >= 0).all(), 'SOLVER_OR_RETURNED_DOMAIN:' + label)
    need(np.array_equal(result.y[:, 0], np.asarray(initial)), 'INITIAL_CARRYOVER:' + label)
    return result


def scaled_difference(np, left, right, absolute, relative):
    need(left.shape == right.shape and np.isfinite(left).all() and np.isfinite(right).all(), 'FINITE_COMPARISON')
    value = float(np.max(abs(left - right) / (absolute + relative * np.maximum(abs(left), abs(right)))))
    need(math.isfinite(value), 'FINITE_SCALED_ERROR')
    return value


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


class ReadOnlyFinder:
    """Expose only the two registered distribution roots after no-site startup."""
    def __init__(self, packages):
        self.packages = packages

    def find_spec(self, fullname, path=None, target=None):
        if path is not None or fullname not in self.packages:
            return None
        root = Path(self.packages[fullname]['site_root'])
        spec = importlib.machinery.PathFinder.find_spec(fullname, [str(root)])
        need(spec is not None and Path(spec.origin).resolve().is_relative_to(root.resolve()), 'LIBRARY_ORIGIN')
        return spec

    def find_distributions(self, context=None):
        wanted = getattr(context, 'name', None)
        return [importlib.metadata.Distribution.at(row['dist_info']) for name, row in self.packages.items()
            if wanted is None or wanted.lower().replace('_', '-') == name]


def numerical_modules(packages):
    need(sys.flags.no_site and sys.dont_write_bytecode and not {'numpy', 'scipy'} & set(sys.modules), 'FRESH_NO_SITE_RUNTIME')
    stdlib = Path(sysconfig.get_path('stdlib'))
    sys.path[:] = [str(stdlib), str(stdlib / 'lib-dynload')]
    sys.meta_path.insert(0, ReadOnlyFinder(packages))
    np = importlib.import_module('numpy')
    scipy = importlib.import_module('scipy')
    integrate = importlib.import_module('scipy.integrate')
    for name, module in (('numpy', np), ('scipy', scipy)):
        need(module.__version__ == packages[name]['version'] and Path(module.__file__).resolve().is_relative_to(
            (Path(packages[name]['site_root']) / name).resolve()), 'IMPORTED_NUMERICAL_IDENTITY')
    return np, scipy, integrate.solve_ivp


def execute(np, solve, core, journal, record):
    parameters = core.nominal_parameters()
    initial = np.asarray([core.nominal_initial_state()[name] for name in core.STATE_NAMES], dtype=np.float64)
    baseline_grid = np.concatenate(([0.], np.geomspace(1e-5, 100., 19)))
    branch_grid = np.concatenate(([0.], np.geomspace(1e-5, 100., 39)))
    trajectories = {}
    journal.append({'initial': initial})
    for accuracy, tolerance in PROTOCOL['tolerances'].items():
        baseline = solve_segment(np, solve, core, initial, parameters, accuracy + '_baseline', baseline_grid,
            tolerance, journal, record['segments'])
        endpoint = baseline.y[:, -1].copy()
        trajectories[accuracy + '_baseline'] = baseline.y
        for branch in ('control', 'step'):
            changed = dict(parameters)
            if branch == 'step':
                changed['ATPase_Vmax'] *= PROTOCOL['ATPase_multiplier']
            solution = solve_segment(np, solve, core, endpoint, changed, accuracy + '_' + branch,
                branch_grid, tolerance, journal, record['segments'])
            trajectories[accuracy + '_' + branch] = solution.y
    return trajectories, initial, parameters


def assess(np, core, trajectories, initial, parameters, path):
    maxima = {'states': 0., 'rates': 0., 'pools': 0., 'immediate_ATPase_identity': 0.}
    weights = np.asarray([[int(name in group) for name in core.STATE_NAMES] for group in
        (('ATP', 'ADP', 'AMP'), ('NAD', 'NADH'), ('NTP', 'NDP'), ('Phosphocreatine', 'Creatine'))])
    origin = weights @ initial
    diagnostics = {}
    with np.load(path, allow_pickle=False) as saved:
        for phase in ('baseline', 'control', 'step'):
            maxima['states'] = max(maxima['states'], scaled_difference(np, trajectories['coarse_' + phase],
                trajectories['fine_' + phase], CRITERIA['state_absolute_M'], CRITERIA['state_relative']))
            maxima['rates'] = max(maxima['rates'], scaled_difference(np, saved['coarse_' + phase + '_rates'],
                saved['fine_' + phase + '_rates'], CRITERIA['rate_absolute_M_per_min'], CRITERIA['rate_relative']))
        for label, states in trajectories.items():
            drift = abs(weights @ states - origin[:, None])
            maxima['pools'] = max(maxima['pools'], float(np.max(drift / (
                CRITERIA['pool_absolute_M'] + CRITERIA['pool_relative'] * abs(origin[:, None])))))
        for accuracy in PROTOCOL['tolerances']:
            endpoint = trajectories[accuracy + '_baseline'][:, -1]
            state = {name: float(value) for name, value in zip(core.STATE_NAMES, endpoint)}
            changed = dict(parameters)
            changed['ATPase_Vmax'] *= 2
            before_rates = core.rates(state, parameters)
            after_rates = core.rates(state, changed)
            delta = after_rates['ATPase'] - before_rates['ATPase']
            before = core.rhs_minutes(state, parameters)
            after = core.rhs_minutes(state, changed)
            for index, name in enumerate(core.STATE_NAMES):
                expected = {'ATP': -delta, 'ADP': delta, 'Phosphate': delta}.get(name, 0.)
                gross = sum(abs(coefficient) * (abs(before_rates[reaction]) + abs(after_rates[reaction]))
                    for coefficient, reaction in zip(core.STOICHIOMETRY[index], core.RATE_NAMES))
                error = abs(after[name] - before[name] - expected) / (
                    CRITERIA['identity_absolute_M_per_min'] + CRITERIA['identity_relative_gross'] * gross)
                maxima['immediate_ATPase_identity'] = max(maxima['immediate_ATPase_identity'], error)
            diagnostics[accuracy] = {'baseline_terminal_max_abs_RHS_M_per_min': max(map(abs, before.values())),
                'steady_state_claimed': False}
    return {'passed': all(math.isfinite(value) and value <= 1 for value in maxima.values()),
        'maximum_scaled_errors': maxima, 'baseline_diagnostics': diagnostics,
        'returned_records': sum(values.shape[1] for values in trajectories.values()),
        'all_returned_states_nonnegative': True, 'own_baseline_carryover_exact': True}


def write_new(path, payload):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        need(stream.write(payload) == len(payload), 'COMPLETE_WRITE')
        stream.flush()
        os.fsync(stream.fileno())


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
        'steady_state_claimed': False, 'birth_demand_join': False}
    try:
        core = load_core()
        np, scipy, solve = numerical_modules(shared_metadata())
        record['numerical_versions'] = {'numpy': np.__version__, 'scipy': scipy.__version__}
        record['numerical_module_origins'] = {'numpy': np.__file__, 'scipy': scipy.__file__}
        journal = ArrayJournal(np, ROOT / RAW)
        trajectories, initial, parameters = execute(np, solve, core, journal, record)
        record['assessment'] = assess(np, core, trajectories, initial, parameters, ROOT / RAW)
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
    write_new(ROOT / LAUNCH, encoded({'protocol_sha256': expected_sha,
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
    result.update(protocol_sha256=expected_sha, launch_sha256=digest(ROOT / LAUNCH),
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

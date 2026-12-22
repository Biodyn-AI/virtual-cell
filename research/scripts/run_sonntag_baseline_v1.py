"""Unchanged native engineering diagnostic; native calls require a frozen plan."""
import argparse
import hashlib
import importlib.util
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/home/ubuntu/.cache/vhcell-mtor-source-v1/BIOMD0000000580_url.xml')
NOTE = SOURCE.with_name('curation_notes.txt')
SOURCE_SHA = 'ea8644c74f15bc5f0898d65c0d1bef000b38b2e38f28f8e732aeeadc8eeaf79a'
SCHEMA = 'vhcell.sonntag_engineering_plan.v1'
PHASE = 'results/resource_budget_phase_v6.json'
PHASE_SHA = '0f66e38d19cd710f7fab43b43130ac60eafb72c444291eb4b7c8842874756665'
GRID = np.linspace(0, 120, 25)
LIMITS = {'cpu': 0, 'child_CPU_seconds': 90, 'child_wall_seconds': 90,
          'outer_wall_seconds': 120, 'outer_kill_grace_seconds': 5,
          'RSS_bytes': 512*1024**2, 'raw_bytes': 65536, 'code_phase_bytes': 131072,
          'combined_worker_log_bytes': 4096}
CRITERIA = {'standard_rtol': 1e-7, 'standard_atol': 1e-10,
            'tight_rtol': 1e-9, 'tight_atol': 1e-12, 'maximum_num_steps': 100000,
            'initial_atol': 1e-12, 'negative_allowance': 1e-10,
            'state_atol': 1e-7, 'state_rtol': 1e-5,
            'rate_atol': 1e-8, 'rate_rtol': 1e-4,
            'pool_atol': 1e-8, 'pool_rtol': 1e-7}
POOLS = [['IR_beta', 'IR_beta_pY1146', 'IR_beta_refractory'], ['IRS1', 'IRS1_p', 'IRS1_pS636'],
         ['AMPK', 'AMPK_pT172'], ['Akt_T308', 'Akt_pT308'], ['Akt_S473', 'Akt_pS473'],
         ['mTORC1', 'mTORC1_pS2448'], ['mTORC2', 'mTORC2_pS2481'], ['p70S6K', 'p70S6K_pT389'],
         ['PRAS40_T246', 'PRAS40_pT246'], ['PRAS40_S183', 'PRAS40_pS183'],
         ['TSC1_TSC2_pT1462', 'TSC1_TSC2_pS1387'], ['PI3K_variant', 'PI3K_variant_p']]
STEP = 'piecewise(0, time < -1, piecewise(0, time < 0, 10))'
JOB = ROOT / 'runs/sonntag_engineering_v1'
RESULT = ROOT / 'results/sonntag_engineering_baseline_v1.json'
SUPERVISOR = ROOT / 'scripts/supervise_lm_payloads.py'
SUPERVISOR_SHA = '2aea1271da05b53ce41f650bdd119052041448466da5b7238a1488868e96009d'
CODE_PHASE_FILES = [
    'scripts/run_sonntag_baseline_v1.py', 'tests/test_sonntag_baseline.py', 'docs/SONNTAG_BASELINE_PLAN.md',
    'models/sonntag_engineering_draft_v1.json', 'models/sonntag_engineering_draft_v2.json',
    'models/sonntag_engineering_draft_v3.json', 'models/sonntag_engineering_protocol_v1.json',
    'code_history/sonntag_baseline_unexecuted_v1.zip', 'code_history/sonntag_baseline_unexecuted_v2.zip',
    'results/sonntag_engineering_root_review_v2.json', 'results/sonntag_engineering_root_review_v3.json',
    'code_history/review_sonntag_engineering_v3_root.py',
    'results/sonntag_engineering_independent_prelaunch_review_v2.json',
    'results/sonntag_engineering_independent_prelaunch_review_v3.json',
    'code_history/review_sonntag_engineering_v2_metabolism.py', 'code_history/review_sonntag_engineering_v3_metabolism.py',
    'results/sonntag_engineering_baseline_v1.json', 'results/sonntag_engineering_completed_v1.json',
    'scripts/__pycache__/run_sonntag_baseline_v1.cpython-311.pyc',
    'tests/__pycache__/test_sonntag_baseline.cpython-311.pyc']


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_frozen(plan):
    if (plan.get('schema') != SCHEMA or plan.get('status') != 'FROZEN_ROOT_REVIEWED'
            or plan.get('grid') != GRID.tolist() or plan.get('criteria') != CRITERIA
            or plan.get('limits') != LIMITS or plan.get('code_phase_files') != CODE_PHASE_FILES):
        raise ValueError('Exact frozen engineering protocol required')


def authenticate(plan_path, expected, plan):
    if sha(plan_path) != expected: raise ValueError('Protocol changed')
    for name, digest in plan['input_sha256'].items():
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        if path.is_symlink() or (path.is_absolute() and not path.is_relative_to(ROOT) and path not in (SOURCE, NOTE)):
            raise ValueError('Unexpected source path/alias')
        if sha(path) != digest: raise ValueError('Pinned input changed: ' + name)
    if plan['packages'] != {name: version(name) for name in ('libroadrunner', 'python-libsbml', 'numpy')}:
        raise ValueError('Registered package versions changed')


def phase_usage():
    code = 0
    for name in CODE_PHASE_FILES:
        path = ROOT/name
        if path.is_symlink(): raise ValueError('Code phase alias rejected')
        if path.exists():
            if not path.is_file(): raise ValueError('Code phase regular file required')
            code += path.stat().st_size
    raw = sum(p.stat().st_size for p in JOB.rglob('*') if p.is_file()) if JOB.exists() else 0
    return code, raw


def check_budget(visible, free, memory, code, raw):
    if not (0 <= code <= LIMITS['code_phase_bytes'] and 0 <= raw <= LIMITS['raw_bytes']):
        raise ValueError('Complete code/raw phase hard cap failed')
    remaining = LIMITS['code_phase_bytes']-code + LIMITS['raw_bytes']-raw
    if (visible + 2*1024**2 + remaining >= 1024**3
            or free - 2*1024**2 - remaining <= 1024**3 or memory < 6*1024**3):
        raise ValueError('Project/rootfs/memory including remaining phase allowances failed')


def resources():
    if sha(ROOT / PHASE) != PHASE_SHA: raise ValueError('Resource phase changed')
    phase = json.loads((ROOT / PHASE).read_text())
    visible = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free
    memory = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                      if x.startswith('MemAvailable:'))) * 1024
    if phase['reserved_future_output_bytes'] != 2*1024**2: raise ValueError('Exact v6 reserve required')
    code, raw = phase_usage(); check_budget(visible, free, memory, code, raw)
    return {'project_visible_bytes': visible, 'root_free_bytes': free, 'MemAvailable_bytes': memory,
            'complete_code_phase_bytes': code, 'raw_job_bytes': raw,
            'reserved_remaining_phase_bytes': LIMITS['code_phase_bytes']-code + LIMITS['raw_bytes']-raw}


def check_initial_assignments(profile):
    if len(profile['species']) != 39 or len(profile['rules']) != 13 or len(profile['boundary']) != 13:
        raise ValueError('Exact native ownership counts required')
    for sid in ('Insulin', 'Amino_Acids'):
        if profile['rules'].get(sid) != STEP or profile['initials'][sid] != 10:
            raise ValueError('Unchanged native t0 input assignment required')
    for sid in profile['boundary']:
        if sid in ('Insulin', 'Amino_Acids'): continue
        scale = 'scale_' + sid
        target = sid[:-4] if sid.endswith('_obs') else ''
        target = {'mTOR_pS2448': 'mTORC1_pS2448', 'mTOR_pS2481': 'mTORC2_pS2481'}.get(target, target)
        if (profile['rules'].get(sid) != scale + ' * ' + target or profile['parameters'].get(scale) != 1
                or profile['initials'][sid] != profile['initials'].get(target)):
            raise ValueError('Unchanged scale-one t0 observer required: ' + sid)


def check_pools(reactions):
    for pool in POOLS:
        for reaction in reactions:
            net = sum(n for sid, n in reaction['products'] if sid in pool) - sum(n for sid, n in reaction['reactants'] if sid in pool)
            if net != 0: raise ValueError('Native formal pool is not conserved')


def source_profile():
    if sha(SOURCE) != SOURCE_SHA: raise ValueError('Native source changed')
    if (SOURCE.parent.is_symlink() or SOURCE.parent.stat().st_uid != os.getuid()
            or SOURCE.parent.stat().st_mode & 0o777 != 0o700):
        raise ValueError('Original owned source cache required')
    import libsbml  # Structural read only; no JIT/rate evaluation.
    doc = libsbml.readSBMLFromFile(str(SOURCE)); model = doc.getModel()
    if doc.getNumErrors() or model is None: raise ValueError('Clean native XML parse required')
    if (model.getNumSpecies(), model.getNumReactions(), model.getNumRules(), model.getNumFunctionDefinitions(),
        model.getNumEvents(), model.getNumInitialAssignments()) != (39, 26, 13, 15, 0, 0):
        raise ValueError('Native structure changed')
    profile = {'species': [s.getId() for s in model.getListOfSpecies()],
               'initials': {s.getId(): s.getInitialConcentration() for s in model.getListOfSpecies()},
               'boundary': [s.getId() for s in model.getListOfSpecies() if s.getBoundaryCondition()],
               'reactions': [r.getId() for r in model.getListOfReactions()],
               'rules': {r.getVariable(): libsbml.formulaToL3String(r.getMath()) for r in model.getListOfRules()},
               'parameters': {p.getId(): p.getValue() for p in model.getListOfParameters()}}
    rows = [{'reactants': [(s.getSpecies(), s.getStoichiometry()) for s in r.getListOfReactants()],
             'products': [(s.getSpecies(), s.getStoichiometry()) for s in r.getListOfProducts()]}
            for r in model.getListOfReactions()]
    check_pools(rows); check_initial_assignments(profile)
    return profile


def assess_trace(trace, profile):
    if trace.shape != (len(GRID), 66) or not np.array_equal(trace[:, 0], GRID) or not np.isfinite(trace).all():
        raise ValueError('Exact finite native time/species/rate output required')
    concentrations = trace[:, 1:40]
    if np.min(concentrations) < -CRITERIA['negative_allowance']:
        raise ValueError('State negativity exceeds declared numerical allowance')
    initial = np.asarray([profile['initials'][sid] for sid in profile['species']])
    if np.max(np.abs(concentrations[0] - initial)) > CRITERIA['initial_atol']:
        raise ValueError('Stored t0 concentrations differ from native declarations')
    columns = {sid: concentrations[:, i] for i, sid in enumerate(profile['species'])}
    assignment_error = 0.0
    for sid in profile['boundary']:
        expected = np.full(len(GRID), 10.) if sid in ('Insulin', 'Amino_Acids') else columns[profile['rules'][sid].split(' * ')[1]]
        assignment_error = max(assignment_error, float(np.max(np.abs(columns[sid] - expected))))
    if assignment_error > CRITERIA['initial_atol']: raise ValueError('Native assignment output mismatch')
    pool_error = 0.
    for pool in POOLS:
        initial_total = sum(profile['initials'][sid] for sid in pool)
        observed = sum(columns[sid] for sid in pool)
        pool_error = max(pool_error, float(np.max(np.abs(observed - initial_total))) /
                         (CRITERIA['pool_atol'] + CRITERIA['pool_rtol'] * abs(initial_total)))
    if pool_error > 1: raise ValueError('Source-coordinate formal pool drift')
    return {'minimum_concentration': float(concentrations.min()), 'assignment_max_absolute_error': assignment_error,
            'maximum_formal_pool_normalized_error': pool_error, 'negative_values_clipped': 0}


def compare(standard, tight):
    errors = {}
    for name, columns in [('state', slice(1, 40)), ('rate', slice(40, 66))]:
        a, b = standard[:, columns], tight[:, columns]
        error = float(np.max(np.abs(a-b)/(CRITERIA[name+'_atol'] + CRITERIA[name+'_rtol'] * np.maximum(np.abs(a), np.abs(b)))))
        if not np.isfinite(error) or error > 1: raise ValueError('All-' + name + ' numerical convergence failed')
        errors[name + '_maximum_normalized_error'] = error
    return errors


def fresh_directory(path):
    if path.exists() or path.is_symlink(): raise FileExistsError('Fresh run directory required')
    path.mkdir(mode=0o700)


def save_trace(path, trace, profile):
    with path.open('xb') as stream:
        np.savez_compressed(stream, time=trace[:, 0], concentrations=trace[:, 1:40],
                            reaction_rates=trace[:, 40:66], species=np.asarray(profile['species']),
                            reaction_ids=np.asarray(profile['reactions']), assignment_ids=np.asarray(profile['boundary']))
    os.chmod(path, 0o600)


def require_worker_directory(path):
    if (not path.is_dir() or path.is_symlink() or path.stat().st_uid != os.getuid()
            or path.stat().st_mode & 0o777 != 0o700
            or any(p.name != 'worker.log' or p.is_symlink() for p in path.iterdir())):
        raise ValueError('Fresh owned controller-created worker directory required')


def worker(plan_path, expected):
    plan = json.loads(plan_path.read_text()); require_frozen(plan); authenticate(plan_path, expected, plan)
    require_worker_directory(JOB)
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90)); resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536)); os.umask(0o077)
    profile = source_profile()
    if profile != plan['profile']: raise ValueError('Registered structural profile changed')
    import roadrunner  # First native model/JIT path, after all frozen guards.
    traces = {}; checks = {}
    for name in ('standard', 'tight'):
        engine = roadrunner.RoadRunner(str(SOURCE))
        if (set(engine.model.getFloatingSpeciesIds()) != set(profile['species']) - set(profile['boundary'])
                or set(engine.model.getBoundarySpeciesIds()) != set(profile['boundary'])
                or set(engine.model.getReactionIds()) != set(profile['reactions'])):
            raise ValueError('RoadRunner ownership/order conformance failed')
        engine.setIntegrator('cvode'); integrator = engine.integrator
        integrator.relative_tolerance = CRITERIA[name+'_rtol']; integrator.absolute_tolerance = CRITERIA[name+'_atol']
        integrator.stiff = True; integrator.variable_step_size = False; integrator.maximum_num_steps = CRITERIA['maximum_num_steps']
        selections = ['time'] + ['[' + sid + ']' for sid in profile['species']] + profile['reactions']
        trace = np.array(engine.simulate(0, 120, len(GRID), selections=selections), dtype=float, copy=True)
        save_trace(JOB / (name + '.npz'), trace, profile)  # Preserve before numerical rejection.
        checks[name] = assess_trace(trace, profile); traces[name] = trace
    checked = {'conditions': checks, 'convergence': compare(traces['standard'], traces['tight'])}
    authenticate(plan_path, expected, plan)
    body = (json.dumps(checked, indent=2) + '\n').encode()
    with (JOB / 'worker_result.json').open('xb') as stream: stream.write(body)


def parse_rss(status):
    for line in status.splitlines():
        if line.startswith('VmRSS:'): return int(line.split()[1]) * 1024
    return None


def aggregate_rss(descendants):
    total = 0
    for pid in {os.getpid()} | {item['pid'] for item in descendants}:
        try: total += parse_rss(Path('/proc', str(pid), 'status').read_text()) or 0
        except FileNotFoundError: pass
    return total


def load_supervisor():
    if sha(SUPERVISOR) != SUPERVISOR_SHA: raise ValueError('Reviewed supervisor changed')
    spec = importlib.util.spec_from_file_location('reviewed_owned_process_supervisor', SUPERVISOR)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def run(plan_path, expected):
    plan = json.loads(plan_path.read_text()); require_frozen(plan); authenticate(plan_path, expected, plan)
    if RESULT.exists() or RESULT.is_symlink(): raise FileExistsError('Fresh result required')
    before = resources(); fresh_directory(JOB)
    os.sched_setaffinity(0, {0})
    report = {'schema': 'vhcell.sonntag_engineering_baseline.v1', 'passed': False, 'protocol_sha256': expected,
              'resources_before': before, 'published_reproduction_or_validation': False}
    supervisor = load_supervisor(); peak = [0]
    environment = {'LD_LIBRARY_PATH': str(Path(sys.base_prefix)/'lib'), 'OPENBLAS_NUM_THREADS': '1',
                   'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1',
                   'PYTHONNOUSERSITE': '1', 'TMPDIR': str(JOB)}
    # The reviewed helper clears its child's environment. Preserve HOME's
    # existing value; only task cache/thread/library settings are supplied.
    if 'HOME' in os.environ: environment['HOME'] = os.environ['HOME']
    try:
        def live_floors():
            resources()  # Includes live project/code/raw caps and full remaining reserves.
            rss = aggregate_rss(supervisor.owned_descendants())
            peak[0] = max(peak[0], rss)
            if peak[0] > LIMITS['RSS_bytes']: raise MemoryError('Owned aggregate RSS ceiling')
            if sum(p.stat().st_size for p in JOB.rglob('*') if p.is_file()) > LIMITS['raw_bytes']:
                raise ValueError('Raw job-file ceiling exceeded')
        command = ['/usr/bin/env'] + [key+'='+value for key, value in environment.items()] + [
            sys.executable, str(Path(__file__)), '--worker', '--plan', str(plan_path), '--plan-sha256', expected]
        report['supervisor'] = supervisor.supervised(command, JOB/'worker.log',
            wall_seconds=LIMITS['child_wall_seconds'], grace_seconds=5,
            log_cap=LIMITS['combined_worker_log_bytes'], probe=live_floors)
        report.update(worker_exit_code=report['supervisor']['controller_returncode'], sampled_aggregate_peak_RSS_bytes=peak[0],
                      reported_child_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024)
        if not report['supervisor']['passed']: raise RuntimeError('Native worker failed; raw outputs preserved')
        if report['reported_child_peak_RSS_bytes'] > LIMITS['RSS_bytes']: raise MemoryError('Post-exit child RSS ceiling')
        report['checks'] = json.loads((JOB/'worker_result.json').read_text()); report['passed'] = True
    except Exception as error:
        report['error'] = type(error).__name__ + ': ' + str(error)
    finally:
        report['artifacts'] = {str(p.relative_to(ROOT)): {'bytes': p.stat().st_size, 'sha256': sha(p)}
                               for p in JOB.rglob('*') if p.is_file()}
        report['raw_file_bytes'] = sum(row['bytes'] for row in report['artifacts'].values())
        if report['raw_file_bytes'] > LIMITS['raw_bytes']: report.update(passed=False, budget_error='Raw ceiling exceeded')
        try:
            authenticate(plan_path, expected, plan); report['resources_after'] = resources()
        except Exception as error: report.update(passed=False, authentication_or_resource_error=str(error))
        body = (json.dumps(report, separators=(',', ':'), allow_nan=False) + '\n').encode()
        code, _ = phase_usage()
        if code+len(body) > LIMITS['code_phase_bytes']: raise ValueError('Result would exceed complete code-phase cap')
        with RESULT.open('xb') as stream: stream.write(body)
    print(json.dumps({'passed': report['passed'], 'result': str(RESULT), 'sha256': sha(RESULT)}))
    if not report['passed']: raise SystemExit(1)


def prepare(destination):
    profile = source_profile(); before = resources()
    names = [str(SOURCE), str(NOTE), 'scripts/run_sonntag_baseline_v1.py', 'tests/test_sonntag_baseline.py',
             'docs/SONNTAG_BASELINE_PLAN.md', 'results/sonntag_static_readiness_v1.json',
             'results/mtor_source_acquisition_completed_v1.json', 'requirements.lock.txt', PHASE,
             'scripts/supervise_lm_payloads.py', 'tests/test_lm_payload_supervisor.py',
             'models/sonntag_engineering_draft_v1.json', 'code_history/sonntag_baseline_unexecuted_v1.zip',
             'models/sonntag_engineering_draft_v2.json', 'code_history/sonntag_baseline_unexecuted_v2.zip']
    pins = {name: sha(Path(name) if Path(name).is_absolute() else ROOT/name) for name in names}
    plan = {'schema': SCHEMA, 'status': 'DRAFT', 'grid': GRID.tolist(), 'limits': LIMITS,
            'criteria': CRITERIA, 'input_sha256': pins, 'profile': profile, 'resources_at_preparation': before,
            'code_phase_files': CODE_PHASE_FILES,
            'packages': {name: version(name) for name in ('libroadrunner', 'python-libsbml', 'numpy')},
            'scope': 'Chosen engineering0..120minutes/5min grid. Unchanged source-relative coordinates; no published horizon, physical scaling, external validation or coupling.',
            't0_structural_proof': 'Native input step is10 at0; all11 scale-one observables match native zero phosphorylated initials.',
            'kinetic_or_model_calls_during_preparation': 0, 'root_is_sole_launcher': True}
    with destination.open('x') as stream: json.dump(plan, stream, separators=(',', ':')); stream.write('\n')
    print(json.dumps({'draft': str(destination), 'sha256': sha(destination), 'native_calls': 0}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--prepare', type=Path)
    parser.add_argument('--plan', type=Path); parser.add_argument('--plan-sha256'); parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.prepare: prepare(args.prepare)
    elif args.plan and args.plan_sha256:
        worker(args.plan, args.plan_sha256) if args.worker else run(args.plan, args.plan_sha256)
    else: parser.error('Prepare or explicit frozen plan/hash required')

"""Numerical follow-up only; unchanged v1 assessments and biological source."""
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
ORIGINAL = ROOT/'scripts/run_pancreas_baseline_v1.py'
ORIGINAL_SHA = '9d0b059228ee591dbe3d403fa5dc1434cc7b0b393f53f616c33466c90aa65fa6'
PHASE = 'results/resource_budget_phase_v12.json'
PHASE_SHA = '31c5a2257fe23394cdb503c152d010b1029f8d0628376c8bb4cbc5fd496742ba'
SCHEMA = 'vhcell.pancreas_numerical_refinement_plan.v2'
JOB = ROOT/'runs/pancreas_native_refinement_v2'
RESULT = ROOT/'results/pancreas_native_refinement_v2.json'
INTEGRATION = {'standard_rtol': 1e-10, 'standard_atol': 1e-13, 'tight_rtol': 1e-12, 'tight_atol': 1e-15}
LIMITS = {'cpu': 0, 'child_CPU_seconds': 90, 'child_wall_seconds': 90, 'outer_wall_seconds': 120,
          'outer_kill_grace_seconds': 5, 'RSS_bytes': 512*1024**2, 'code_bytes': 49152, 'raw_bytes': 65536,
          'worker_log_bytes': 4096}
FILES = ['scripts/run_pancreas_refinement_v2.py', 'tests/test_pancreas_refinement.py',
    'docs/PANCREAS_NUMERICAL_REFINEMENT_V2.md', 'models/pancreas_native_refinement_draft_v2.json',
    'models/pancreas_native_refinement_protocol_v2.json', 'results/pancreas_native_refinement_v2.json',
    'results/pancreas_native_refinement_root_review_v2.json', 'results/pancreas_native_refinement_peer_review_v2.json',
    'code_history/review_pancreas_native_refinement_v2_root.py', 'code_history/review_pancreas_native_refinement_v2_metabolism.py',
    'results/pancreas_native_refinement_completed_v2.json']


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def original():
    if sha(ORIGINAL) != ORIGINAL_SHA: raise ValueError('Original v1 code changed')
    spec = importlib.util.spec_from_file_location('unchanged_pancreas_v1', ORIGINAL)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def acceptance():
    return {k: v for k, v in original().CRITERIA.items() if k not in INTEGRATION}


def controls(status):
    old = original()
    return {'schema': SCHEMA, 'status': status, 'integration': INTEGRATION, 'acceptance': acceptance(),
            'grid': old.GRID.tolist(), 'conditions': old.CONDITIONS, 'profile': old.source_profile(),
            'limits': LIMITS, 'phase_files': FILES}


def require_frozen(plan):
    if any(plan.get(k) != v for k, v in controls('FROZEN_ROOT_REVIEWED').items()):
        raise ValueError('Exact frozen follow-up required')


def authenticate(path, expected, plan):
    original().authenticate(path, expected, plan)
    if sha(ROOT/PHASE) != PHASE_SHA: raise ValueError('Resource phase changed')


def usage():
    code = 0
    for name in FILES:
        p = ROOT/name
        if p.is_symlink(): raise ValueError('Code alias rejected')
        if p.exists():
            if not p.is_file(): raise ValueError('Regular code-phase file required')
            code += p.stat().st_size
    raw = sum(p.stat().st_size for p in JOB.rglob('*') if p.is_file()) if JOB.exists() else 0
    return code, raw


def check_budget(visible, free, memory, code, raw):
    if not (0 <= code <= 49152 and 0 <= raw <= 65536): raise ValueError('New phase hard cap')
    remaining = 49152-code+65536-raw
    if visible+1572864+remaining >= 1024**3 or free-1572864-remaining <= 1024**3 or memory < 6*1024**3:
        raise ValueError('Hard floors including full remaining phase allowances')


def resources():
    if sha(ROOT/PHASE) != PHASE_SHA: raise ValueError('Resource phase changed')
    visible = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free
    memory = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    code, raw = usage(); check_budget(visible, free, memory, code, raw)
    return {'project_bytes': visible, 'root_free_bytes': free, 'MemAvailable_bytes': memory,
            'complete_code_bytes': code, 'raw_bytes': raw}


def worker(path, expected):
    plan = json.loads(path.read_text()); require_frozen(plan); authenticate(path, expected, plan)
    old = original(); prior = old.helpers().prior_helpers(); prior.require_worker_directory(JOB)
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90)); resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536)); os.umask(0o077)
    profile = plan['profile']; constants = old.constant_parameters(); traces = {}; checks = {}; convergence = {}
    import roadrunner  # First native model path, after frozen guards.
    for condition, dose in old.CONDITIONS.items():
        for tolerance in ('standard', 'tight'):
            key = condition+'_'+tolerance; engine = roadrunner.RoadRunner(str(old.SOURCE))
            if (set(engine.model.getFloatingSpeciesIds()) != set(profile['dynamic'])
                    or set(engine.model.getBoundarySpeciesIds()) != set(profile['boundary'])
                    or set(engine.model.getReactionIds()) != set(profile['reactions'])):
                raise ValueError('Native ownership mismatch')
            before = {sid: float(engine[sid]) for sid in constants}
            if before != constants: raise ValueError('Fresh source constants differ')
            engine['sim_glc_ext'] = dose
            old.check_input_change(before, {sid: float(engine[sid]) for sid in constants}, dose)
            engine.setIntegrator('cvode'); integ = engine.integrator
            integ.relative_tolerance = INTEGRATION[tolerance+'_rtol']; integ.absolute_tolerance = INTEGRATION[tolerance+'_atol']
            integ.stiff = True; integ.variable_step_size = False
            integ.maximum_num_steps = old.CRITERIA['maximum_num_steps']
            values = np.array(engine.simulate(times=old.GRID.tolist(), selections=old.selections(profile)), dtype=float, copy=True)
            old.save_trace(JOB/(key+'.npz'), values)  # Preserve before unchanged v1 assessment.
            checks[key] = old.assess(values, profile, dose); traces[key] = values
            old.check_input_change(before, {sid: float(engine[sid]) for sid in constants}, dose)
        convergence[condition] = old.compare(traces[condition+'_standard'], traces[condition+'_tight'])
    prefix = old.GRID < 60
    for tolerance in ('standard', 'tight'):
        convergence['preswitch_'+tolerance] = old.compare(traces['source_default_'+tolerance][prefix], traces['input10_'+tolerance][prefix])
    authenticate(path, expected, plan)
    with (JOB/'worker_result.json').open('x') as stream:
        json.dump({'conditions': checks, 'convergence': convergence, 'integration': INTEGRATION,
                   'source_and_v1_assessments_unchanged': True, 'constant_parameters_checked': len(constants),
                   'inactive_NaN_areas_preserved': ['mm', 'pm'],
                   'RHS_identity_scope': 'unchanged source S/assignment algebra; no independent native derivative API sampled'}, stream, separators=(',', ':'))


def run(path, expected):
    plan = json.loads(path.read_text()); require_frozen(plan); authenticate(path, expected, plan)
    if RESULT.exists() or RESULT.is_symlink(): raise FileExistsError('Fresh result required')
    old = original(); h = old.helpers(); before = resources(); h.fresh_directory(JOB); os.sched_setaffinity(0, {0})
    prior = h.prior_helpers(); supervisor = prior.load_supervisor(); peak = [0]
    report = {'schema': 'vhcell.pancreas_native_refinement.v2', 'passed': False, 'protocol_sha256': expected,
              'resources_before': before, 'external_biological_validation': False}
    env = {'LD_LIBRARY_PATH': str(Path(sys.base_prefix)/'lib'), 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
           'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1', 'TMPDIR': str(JOB)}
    if 'HOME' in os.environ: env['HOME'] = os.environ['HOME']
    try:
        def probe():
            resources(); peak[0] = max(peak[0], prior.aggregate_rss(supervisor.owned_descendants()))
            if peak[0] > LIMITS['RSS_bytes']: raise MemoryError('Owned aggregate RSS ceiling')
        command = ['/usr/bin/env']+[k+'='+v for k,v in env.items()]+[sys.executable, '-B', str(Path(__file__)), '--worker', '--plan', str(path), '--plan-sha256', expected]
        report['supervisor'] = supervisor.supervised(command, JOB/'worker.log', wall_seconds=90, grace_seconds=5, log_cap=4096, probe=probe)
        report['peak_RSS_bytes'] = peak[0]; report['child_peak_RSS_bytes'] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024
        if not report['supervisor']['passed']: raise RuntimeError('Native follow-up failed; preserve all raw files')
        if report['child_peak_RSS_bytes'] > LIMITS['RSS_bytes']: raise MemoryError('Post-exit RSS ceiling')
        report['checks'] = json.loads((JOB/'worker_result.json').read_text()); report['passed'] = True
    except Exception as error: report['error'] = type(error).__name__+': '+str(error)
    finally:
        report['artifacts'] = {str(p.relative_to(ROOT)): {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in JOB.rglob('*') if p.is_file()}
        try: authenticate(path, expected, plan); report['resources_after'] = resources()
        except Exception as error: report.update(passed=False, final_guard_error=str(error))
        body = (json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n').encode()
        if usage()[0]+len(body) > 49152: raise ValueError('Result exceeds new complete phase cap')
        with RESULT.open('xb') as stream: stream.write(body)
    print(json.dumps({'passed': report['passed'], 'result': str(RESULT), 'sha256': sha(RESULT)}))
    if not report['passed']: raise SystemExit(1)


def prepare(destination):
    old = original()
    names = [str(old.SOURCE), 'scripts/run_pancreas_refinement_v2.py', 'tests/test_pancreas_refinement.py',
        'docs/PANCREAS_NUMERICAL_REFINEMENT_V2.md', PHASE, 'scripts/run_pancreas_baseline_v1.py',
        'models/pancreas_native_reference_protocol_v1.json', 'results/pancreas_native_reference_v1.json',
        'results/pancreas_native_v1_failure_diagnostic.json', 'results/pancreas_native_reference_completed_v1.json',
        'results/pancreas_static_readiness_v1.json', 'results/pancreas_static_owner_correction_v1.json',
        'models/pancreas_event_contract_protocol_v2.json', 'results/pancreas_event_contract_v2.json', 'requirements.lock.txt']
    plan = controls('DRAFT'); plan.update(input_sha256={n: sha(Path(n) if Path(n).is_absolute() else ROOT/n) for n in names},
        packages={n: version(n) for n in ('libroadrunner', 'python-libsbml', 'numpy')}, resources_at_preparation=resources(),
        root_is_sole_launcher=True, native_calls_during_preparation=0,
        reason='Postfailure numerical follow-up: tighter integration only; unchanged all-field criteria and biology. Not blind validation or biological fitting.',
        raw_numeric_bytes=4*len(old.GRID)*66*8, output_columns={'time': [0, 1], 'concentrations': [1, 26], 'rates': [26, 47], 'assignments': [47, 66]},
        source_scope='Mixed-context open adenylate, buffered redox/phosphate, empirical secretion; no Ca/electrical/granules or physical cross-model coupling.',
        inactive_NaNs='Unused source mm/pm areas remain unselected/unmodified; no global all-declarations-finite claim.')
    with destination.open('x') as stream: json.dump(plan, stream, separators=(',', ':')); stream.write('\n')
    print(json.dumps({'draft': str(destination), 'sha256': sha(destination), 'native_calls': 0}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--prepare', type=Path); p.add_argument('--plan', type=Path)
    p.add_argument('--plan-sha256'); p.add_argument('--worker', action='store_true'); a = p.parse_args()
    if a.prepare: prepare(a.prepare)
    elif a.plan and a.plan_sha256: worker(a.plan, a.plan_sha256) if a.worker else run(a.plan, a.plan_sha256)
    else: p.error('Prepare or exact frozen follow-up/hash required')

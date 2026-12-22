"""Literal open-metabolic/empirical pancreatic reference, gated by a frozen plan."""
import argparse
import hashlib
import importlib.util
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import resource
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/home/ubuntu/.cache/vhcell-mtor-source-v1/pancreas_model_0_9_6_v1/pancreas_deepa.xml')
SOURCE_SHA = '77abd13a4d776fc3fd27d6be17e02ebc1e7f2f489799209ed5c5874ac6009f52'
HELPER = ROOT/'scripts/run_pancreas_event_contract_v2.py'
HELPER_SHA = 'fbf6c58acd7b818f24d7f8ead8637a167a79aaaee50101f7c43bcfa91ae95202'
TOY_PLAN = ROOT/'models/pancreas_event_contract_protocol_v2.json'
TOY_RESULT = ROOT/'results/pancreas_event_contract_v2.json'
SCHEMA = 'vhcell.pancreas_native_reference_plan.v1'
JOB = ROOT/'runs/pancreas_native_reference_v1'
RESULT = ROOT/'results/pancreas_native_reference_v1.json'
GRID = np.asarray([0., .000001, .01, .1, 1., 5., 10., 20., 30., 45., 59., 59.999999,
                   60., 60.000001, 61., 65., 75., 90., 120.])
CONDITIONS = {'source_default': 3., 'input10': 10.}
LIMITS = {'cpu': 0, 'child_CPU_seconds': 90, 'child_wall_seconds': 90,
          'outer_wall_seconds': 120, 'outer_kill_grace_seconds': 5, 'RSS_bytes': 512*1024**2,
          'complete_shared_code_bytes': 131072, 'combined_raw_bytes': 65536, 'worker_log_bytes': 4096}
CRITERIA = {'standard_rtol': 1e-7, 'standard_atol': 1e-10, 'tight_rtol': 1e-9, 'tight_atol': 1e-12,
            'maximum_num_steps': 100000, 'negative_allowance': 1e-9, 'initial_atol': 1e-12,
            'state_atol': 1e-7, 'state_rtol': 1e-5, 'rate_atol': 1e-9, 'rate_rtol': 1e-4,
            'assignment_atol': 1e-8, 'assignment_rtol': 1e-5, 'identity_atol': 1e-12, 'identity_rtol': 1e-10}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def helpers():
    if sha(HELPER) != HELPER_SHA: raise ValueError('Accepted helper changed')
    spec = importlib.util.spec_from_file_location('accepted_pancreas_helpers', HELPER)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def source_profile():
    audit = json.loads((ROOT/'results/pancreas_static_readiness_v1.json').read_text())
    if audit['source_sha256'] != SOURCE_SHA: raise ValueError('Static source identity mismatch')
    profile = {'species': [s['id'] for s in audit['species']],
        'initials': {s['id']: s['declared_initial_concentration'] for s in audit['species']},
        'boundary': audit['boundary_species'], 'dynamic': audit['dynamic_species'],
        'reactions': list(audit['reaction_stoichiometry']), 'assignments': list(audit['assignment_formulas']),
        'ATP_coefficients': audit['ATP_extent_sum_coefficients'],
        'adenylate_coefficients': audit['ATP_plus_ADP_extent_sum_coefficients'],
        'cell_volume_nl': audit['compartments']['cell']['declared_size']}
    if (len(profile['species']), len(profile['reactions']), len(profile['assignments']), len(profile['dynamic'])) != (25, 21, 19, 15):
        raise ValueError('Exact source inventory required')
    if profile['adenylate_coefficients'] != {'ATP_ADP_CHANGE': 1.}: raise ValueError('Open adenylate owner changed')
    return profile


def controls(status, profile):
    return {'schema': SCHEMA, 'status': status, 'grid': GRID.tolist(), 'conditions': CONDITIONS,
            'limits': LIMITS, 'criteria': CRITERIA, 'profile': profile}


def require_frozen(plan):
    if any(plan.get(k) != v for k, v in controls('FROZEN_ROOT_REVIEWED', source_profile()).items()):
        raise ValueError('Exact frozen native protocol required')


def check_toy(report):
    if report.get('passed') is not True or report.get('checks', {}).get('t0_glucose') != 3. or report.get('checks', {}).get('t60_glucose') != 10.:
        raise ValueError('Accepted postevent t0/t60 contract required')


def authenticate(path, expected, plan):
    h = helpers(); h.authenticate(path, expected, plan)
    if (SOURCE.is_symlink() or sha(SOURCE) != SOURCE_SHA or SOURCE.parent.is_symlink()
            or SOURCE.parent.stat().st_uid != os.getuid() or SOURCE.parent.stat().st_mode & 0o777 != 0o700):
        raise ValueError('Original owned native source required')
    toy = json.loads(TOY_PLAN.read_text()); h.require_frozen(toy)
    h.authenticate(TOY_PLAN, plan['input_sha256'][str(TOY_PLAN.relative_to(ROOT))], toy)
    check_toy(json.loads(TOY_RESULT.read_text()))


def selections(profile):
    return (['time']+['['+s+']' for s in profile['species']]+profile['reactions']
            +['['+a+']' if a in profile['species'] else a for a in profile['assignments']])


def check_input_change(initial, altered, dose):
    expected = dict(initial); expected['sim_glc_ext'] = dose
    if altered != expected: raise ValueError('Only the registered sim_glc_ext input may change')


def normalized(a, b, atol, rtol):
    return float(np.max(np.abs(a-b)/(atol+rtol*np.maximum(np.abs(a), np.abs(b)))))


def assess(values, profile, dose):
    if values.shape != (len(GRID), 66) or not np.isfinite(values).all() or not np.array_equal(values[:, 0], GRID):
        raise ValueError('Exact finite all-field native array required')
    c = {s: values[:, 1+i] for i, s in enumerate(profile['species'])}
    r = {s: values[:, 26+i] for i, s in enumerate(profile['reactions'])}
    a = {s: values[:, 47+i] for i, s in enumerate(profile['assignments'])}
    if values[:, 1:26].min() < -CRITERIA['negative_allowance'] or np.any(c['atp'] <= 0) or np.any(c['adp'] <= 0):
        raise ValueError('Species positivity/raw ATP-ADP Hill domain failed; no clipping')
    if not np.array_equal(c['glc_ext'], np.where(GRID < 60, 3., dose)):
        raise ValueError('Native event-controlled glucose disagrees with accepted timing')
    # Three assignment-owned concentrations and glucose events override declarations.
    for sid in set(profile['species'])-{'glc_ext', 'nad', 'nadh', 'phos'}:
        if abs(c[sid][0]-profile['initials'][sid]) > CRITERIA['initial_atol']:
            raise ValueError('Native initial concentration changed: '+sid)
    identities = {'datp_dt': sum(coef*r[sid] for sid, coef in profile['ATP_coefficients'].items()),
                  'atp_adp': c['atp']+c['adp'], 'IRS_per_vol': r['IRS']/profile['cell_volume_nl']}
    for sid, factor in [('ext', 1000.), ('cyto', .95), ('mito', .05)]:
        identities[sid] = np.full(len(GRID), factor*profile['cell_volume_nl'])
    errors = {sid: normalized(a[sid], wanted, CRITERIA['identity_atol'], CRITERIA['identity_rtol'])
              for sid, wanted in identities.items()}
    if max(errors.values()) > 1: raise ValueError('Source amount-rate/volume/assignment identity failed')
    return {'minimum_concentration_mM': float(values[:, 1:26].min()), 'identity_normalized_errors': errors,
            'ATP_plus_ADP_initial_final_mM': [float(a['atp_adp'][0]), float(a['atp_adp'][-1])],
            'IRS_initial_final_pmole_per_min': [float(r['IRS'][0]), float(r['IRS'][-1])],
            'negative_values_clipped': 0}


def compare(a, b):
    errors = {name: normalized(a[:, group], b[:, group], CRITERIA[name+'_atol'], CRITERIA[name+'_rtol'])
              for name, group in [('state', slice(1, 26)), ('rate', slice(26, 47)), ('assignment', slice(47, 66))]}
    if any(not math.isfinite(e) or e > 1 for e in errors.values()): raise ValueError('All-field numerical convergence failed')
    return errors


def save_trace(path, values):
    with path.open('xb') as stream: np.savez_compressed(stream, values=values)


def constant_parameters():
    import libsbml  # Static source declarations, no export or modification.
    document = libsbml.readSBMLFromFile(str(SOURCE)); model = document.getModel()
    if document.getNumErrors() or model is None or model.getId() != 'pancreas_deepa_v23': raise ValueError('Native parse changed')
    constants = {p.getId(): p.getValue() for p in model.getListOfParameters() if p.getConstant()}
    if not all(math.isfinite(v) for v in constants.values()): raise ValueError('Constant parameter is nonfinite')
    if {k: constants[k] for k in ('presim_glc_ext', 'sim_glc_ext', 'presim_duration')} != {'presim_glc_ext': 3., 'sim_glc_ext': 3., 'presim_duration': 60.}:
        raise ValueError('Source input defaults changed')
    return constants


def worker(path, expected):
    plan = json.loads(path.read_text()); require_frozen(plan); authenticate(path, expected, plan)
    h = helpers(); old = h.prior_helpers(); old.require_worker_directory(JOB)
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90)); resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536)); os.umask(0o077)
    profile = plan['profile']; constants = constant_parameters(); traces = {}; checks = {}; convergence = {}
    import roadrunner  # First biological model/JIT path, after every frozen guard.
    for condition, dose in CONDITIONS.items():
        for tolerance in ('standard', 'tight'):
            key = condition+'_'+tolerance; engine = roadrunner.RoadRunner(str(SOURCE))
            if (set(engine.model.getFloatingSpeciesIds()) != set(profile['dynamic'])
                    or set(engine.model.getBoundarySpeciesIds()) != set(profile['boundary'])
                    or set(engine.model.getReactionIds()) != set(profile['reactions'])):
                raise ValueError('Native RoadRunner ownership mismatch')
            before = {sid: float(engine[sid]) for sid in constants}
            if before != constants: raise ValueError('Fresh native constant declarations differ')
            engine['sim_glc_ext'] = dose
            check_input_change(before, {sid: float(engine[sid]) for sid in constants}, dose)
            engine.setIntegrator('cvode'); integ = engine.integrator
            integ.relative_tolerance = CRITERIA[tolerance+'_rtol']; integ.absolute_tolerance = CRITERIA[tolerance+'_atol']
            integ.stiff = True; integ.variable_step_size = False; integ.maximum_num_steps = CRITERIA['maximum_num_steps']
            values = np.array(engine.simulate(times=GRID.tolist(), selections=selections(profile)), dtype=float, copy=True)
            save_trace(JOB/(key+'.npz'), values)  # Preserve each complete native array before assessment.
            checks[key] = assess(values, profile, dose); traces[key] = values
            check_input_change(before, {sid: float(engine[sid]) for sid in constants}, dose)
        convergence[condition] = compare(traces[condition+'_standard'], traces[condition+'_tight'])
    prefix = GRID < 60
    # Same-source input history must agree before the only dose switch.
    for tolerance in ('standard', 'tight'):
        convergence['preswitch_'+tolerance] = compare(traces['source_default_'+tolerance][prefix], traces['input10_'+tolerance][prefix])
    authenticate(path, expected, plan)
    with (JOB/'worker_result.json').open('x') as stream:
        json.dump({'conditions': checks, 'convergence': convergence, 'constant_parameters_checked': len(constants),
                   'source_unchanged': True, 'inactive_NaN_areas_unchanged': ['mm', 'pm'],
                   'RHS_identity_scope': 'source stoichiometry and assignment algebra; no independent native derivative API sampled'}, stream, separators=(',', ':'))


def run(path, expected):
    plan = json.loads(path.read_text()); require_frozen(plan); authenticate(path, expected, plan)
    if RESULT.exists() or RESULT.is_symlink(): raise FileExistsError('Fresh result required')
    h = helpers(); before = h.resources(); h.fresh_directory(JOB); os.sched_setaffinity(0, {0})
    old = h.prior_helpers(); supervisor = old.load_supervisor(); peak = [0]
    report = {'schema': 'vhcell.pancreas_native_reference.v1', 'passed': False,
              'protocol_sha256': expected, 'resources_before': before, 'external_biological_validation': False}
    env = {'LD_LIBRARY_PATH': str(Path(sys.base_prefix)/'lib'), 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
           'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1', 'TMPDIR': str(JOB)}
    if 'HOME' in os.environ: env['HOME'] = os.environ['HOME']
    try:
        def probe():
            h.resources(); peak[0] = max(peak[0], old.aggregate_rss(supervisor.owned_descendants()))
            if peak[0] > LIMITS['RSS_bytes']: raise MemoryError('Owned aggregate RSS ceiling')
        command = ['/usr/bin/env']+[k+'='+v for k,v in env.items()]+[sys.executable, str(Path(__file__)), '--worker', '--plan', str(path), '--plan-sha256', expected]
        report['supervisor'] = supervisor.supervised(command, JOB/'worker.log', wall_seconds=90, grace_seconds=5, log_cap=4096, probe=probe)
        report['peak_RSS_bytes'] = peak[0]; report['child_peak_RSS_bytes'] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024
        if not report['supervisor']['passed']: raise RuntimeError('Native worker failed; preserve every raw file')
        if report['child_peak_RSS_bytes'] > LIMITS['RSS_bytes']: raise MemoryError('Post-exit child RSS ceiling')
        report['checks'] = json.loads((JOB/'worker_result.json').read_text()); report['passed'] = True
    except Exception as error: report['error'] = type(error).__name__+': '+str(error)
    finally:
        report['artifacts'] = {str(p.relative_to(ROOT)): {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in JOB.rglob('*') if p.is_file()}
        try: authenticate(path, expected, plan); report['resources_after'] = h.resources()
        except Exception as error: report.update(passed=False, final_guard_error=str(error))
        body = (json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n').encode()
        if h.phase_usage()[0]+len(body) > 131072: raise ValueError('Result exceeds complete shared code phase')
        with RESULT.open('xb') as stream: stream.write(body)
    print(json.dumps({'passed': report['passed'], 'result': str(RESULT), 'sha256': sha(RESULT)}))
    if not report['passed']: raise SystemExit(1)


def prepare(destination):
    h = helpers(); check_toy(json.loads(TOY_RESULT.read_text())); profile = source_profile()
    names = [str(SOURCE), 'scripts/run_pancreas_baseline_v1.py', 'tests/test_pancreas_baseline.py',
             str(HELPER.relative_to(ROOT)), str(TOY_PLAN.relative_to(ROOT)), str(TOY_RESULT.relative_to(ROOT)),
             'results/pancreas_event_contract_root_review_v2.json', 'results/pancreas_event_contract_peer_review_v2.json',
             'results/pancreas_static_readiness_v1.json', 'results/pancreas_static_owner_correction_v1.json',
             'results/pancreas_notice_v1.json', 'results/resource_budget_phase_v9.json', 'requirements.lock.txt']
    plan = controls('DRAFT', profile); plan.update(input_sha256={n: sha(Path(n) if Path(n).is_absolute() else ROOT/n) for n in names},
        packages={n: version(n) for n in ('libroadrunner', 'python-libsbml', 'numpy')}, resources_at_preparation=h.resources(),
        root_is_sole_launcher=True, preparation_native_calls=0,
        output_columns={'time': [0, 1], 'concentrations': [1, 26], 'reaction_extents_per_min': [26, 47], 'assignments': [47, 66]},
        interpretation='Unchanged mixed-context open glycolysis/ATP-ADP and empirical IRS. Source default3->3 and input-only3->10 engineering references, not closed energy/redox/secretion or held-out prediction.',
        event_expectations='Accepted toy reports postevent glucose3 at0 and simulation dose at60; same unchanged source flags checked in static audit.',
        initialization='Native source concentrations, with glc_ext event-owned and nad/nadh/phos rule-owned. No extra preconditioning.',
        inactive_declarations='Unused mm/pm NaN areas preserved and unselected; no source repair/export or global all-quantity-finiteness claim.',
        RHS_ownership='dATP/dt=datp_dt/cyto; d(ATP+ADP)/dt=ATP_ADP_CHANGE/cyto by native S, not a conserved closed adenylate pool. IRS is a boundary-product flux; no ATP debit or granule accumulation.',
        complete_actual_subphase_cap=44000, retained_toy_raw_bytes=7603,
        prospective_raw_numeric_bytes=4*len(GRID)*66*8, no_response_sign_acceptance=True)
    with destination.open('x') as stream: json.dump(plan, stream, separators=(',', ':')); stream.write('\n')
    print(json.dumps({'draft': str(destination), 'sha256': sha(destination), 'native_calls': 0}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--prepare', type=Path); p.add_argument('--plan', type=Path)
    p.add_argument('--plan-sha256'); p.add_argument('--worker', action='store_true'); a = p.parse_args()
    if a.prepare: prepare(a.prepare)
    elif a.plan and a.plan_sha256: worker(a.plan, a.plan_sha256) if a.worker else run(a.plan, a.plan_sha256)
    else: p.error('Prepare or frozen protocol/hash required')

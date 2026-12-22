"""Source-like event timing toy; native execution requires a root-frozen plan."""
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
SCHEMA = 'vhcell.pancreas_event_contract_plan.v2'
PHASE = 'results/resource_budget_phase_v9.json'
PHASE_SHA = 'f3c4d2b9aab1fbe93107f6bc533c7371deb56712fce3375e3edd85260ccf3e29'
GRID = np.asarray([0., .000001, 1., 59.999999, 60., 60.000001, 61., 120.])
LIMITS = {'cpu': 0, 'child_CPU_seconds': 10, 'child_wall_seconds': 15,
          'outer_wall_seconds': 30, 'outer_kill_grace_seconds': 5,
          'RSS_bytes': 512*1024**2, 'raw_bytes': 65536, 'code_phase_bytes': 131072,
          'combined_worker_log_bytes': 4096}
CRITERIA = {'rtol': 1e-9, 'atol': 1e-12, 'integral_atol': .0003, 'maximum_num_steps': 100000}
JOB = ROOT/'runs/pancreas_event_contract_v2'
RESULT = ROOT/'results/pancreas_event_contract_v2.json'
JOBS = [ROOT/'runs/pancreas_event_contract_v1', JOB, ROOT/'runs/pancreas_native_reference_v1']
PRIOR = ROOT/'scripts/run_sonntag_baseline_v1.py'
PRIOR_SHA = 'c829f48cbaa5a6356e76bf1dd3733b4b09877217d1f866720fce1d0cd72bfa2a'
CODE_PHASE_FILES = [
    'scripts/run_pancreas_event_contract_v1.py', 'tests/test_pancreas_event_contract.py',
    'docs/PANCREAS_NUMERICAL_PLAN.md', 'models/pancreas_event_contract_draft_v1.json',
    'models/pancreas_event_contract_protocol_v1.json', 'results/pancreas_event_contract_v1.json',
    'results/pancreas_event_contract_root_review_v1.json', 'results/pancreas_event_contract_peer_review_v1.json',
    'code_history/review_pancreas_event_contract_v1_root.py',
    'code_history/review_pancreas_event_contract_v1_metabolism.py',
    'scripts/run_pancreas_baseline_v1.py', 'tests/test_pancreas_baseline.py',
    'models/pancreas_native_reference_draft_v1.json', 'models/pancreas_native_reference_protocol_v1.json',
    'results/pancreas_native_reference_v1.json', 'results/pancreas_native_reference_root_review_v1.json',
    'results/pancreas_native_reference_peer_review_v1.json',
    'code_history/review_pancreas_native_reference_v1_root.py',
    'code_history/review_pancreas_native_reference_v1_metabolism.py',
    'results/pancreas_native_reference_completed_v1.json',
    'scripts/run_pancreas_event_contract_v2.py', 'tests/test_pancreas_event_contract_v2.py',
    'models/pancreas_event_contract_draft_v2.json', 'models/pancreas_event_contract_protocol_v2.json',
    'results/pancreas_event_contract_v2.json', 'results/pancreas_event_contract_root_review_v2.json',
    'results/pancreas_event_contract_peer_review_v2.json',
    'code_history/review_pancreas_event_contract_v2_root.py',
    'code_history/review_pancreas_event_contract_v2_metabolism.py']

# These two event expressions and all trigger flags match the pinned source.
# The independent integral is solely a software timing fixture, not biology.
TOY_XML = '''<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
 <model id="pancreas_event_order_toy" substanceUnits="pmole" timeUnits="min" volumeUnits="nl" extentUnits="pmole">
  <listOfUnitDefinitions>
   <unitDefinition id="pmole"><listOfUnits><unit kind="mole" exponent="1" scale="-12" multiplier="1"/></listOfUnits></unitDefinition>
   <unitDefinition id="nl"><listOfUnits><unit kind="litre" exponent="1" scale="-9" multiplier="1"/></listOfUnits></unitDefinition>
   <unitDefinition id="min"><listOfUnits><unit kind="second" exponent="1" scale="0" multiplier="60"/></listOfUnits></unitDefinition>
   <unitDefinition id="mM"><listOfUnits><unit kind="mole" exponent="1" scale="-3" multiplier="1"/><unit kind="litre" exponent="-1" scale="0" multiplier="1"/></listOfUnits></unitDefinition>
   <unitDefinition id="mM_min"><listOfUnits><unit kind="mole" exponent="1" scale="-3" multiplier="1"/><unit kind="litre" exponent="-1" scale="0" multiplier="1"/><unit kind="second" exponent="1" scale="0" multiplier="60"/></listOfUnits></unitDefinition>
  </listOfUnitDefinitions>
  <listOfCompartments><compartment id="ext" size="1" spatialDimensions="3" units="nl" constant="true"/></listOfCompartments>
  <listOfSpecies><species id="glc_ext" compartment="ext" initialConcentration="2.8" substanceUnits="pmole" hasOnlySubstanceUnits="false" boundaryCondition="true" constant="false"/></listOfSpecies>
  <listOfParameters><parameter id="presim_duration" value="60" units="min" constant="true"/><parameter id="presim_glc_ext" value="3" units="mM" constant="true"/><parameter id="sim_glc_ext" value="10" units="mM" constant="true"/><parameter id="integral" value="0" units="mM_min" constant="false"/></listOfParameters>
  <listOfRules><rateRule variable="integral"><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>glc_ext</ci></math></rateRule></listOfRules>
  <listOfEvents>
   <event id="event_presimulation" useValuesFromTriggerTime="true"><trigger initialValue="false" persistent="true"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><and/><apply><gt/><ci>presim_duration</ci><cn xmlns:sbml="http://www.sbml.org/sbml/level3/version2/core" sbml:units="min">0</cn></apply><apply><lt/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol><ci>presim_duration</ci></apply></apply></math></trigger><listOfEventAssignments><eventAssignment variable="glc_ext"><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>presim_glc_ext</ci></math></eventAssignment></listOfEventAssignments></event>
   <event id="event_simulation" useValuesFromTriggerTime="true"><trigger initialValue="false" persistent="true"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><geq/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol><ci>presim_duration</ci></apply></math></trigger><listOfEventAssignments><eventAssignment variable="glc_ext"><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>sim_glc_ext</ci></math></eventAssignment></listOfEventAssignments></event>
  </listOfEvents>
 </model>
</sbml>
'''


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def controls(status):
    return {'schema': SCHEMA, 'status': status, 'grid': GRID.tolist(), 'limits': LIMITS,
            'criteria': CRITERIA, 'toy_xml_sha256': hashlib.sha256(TOY_XML.encode()).hexdigest(),
            'code_phase_files': CODE_PHASE_FILES}


def require_frozen(plan):
    if any(plan.get(k) != v for k, v in controls('FROZEN_ROOT_REVIEWED').items()):
        raise ValueError('Exact root-frozen synthetic contract required')


def authenticate(path, expected, plan):
    if sha(path) != expected: raise ValueError('Protocol changed')
    for name, digest in plan['input_sha256'].items():
        p = ROOT/name
        if p.is_symlink() or sha(p) != digest: raise ValueError('Pinned input changed: '+name)
    if plan['packages'] != {n: version(n) for n in ('libroadrunner', 'python-libsbml', 'numpy')}:
        raise ValueError('Package versions changed')


def phase_usage():
    code = 0
    for name in CODE_PHASE_FILES:
        p = ROOT/name
        if p.is_symlink(): raise ValueError('Code alias rejected')
        if p.exists():
            if not p.is_file(): raise ValueError('Regular code file required')
            code += p.stat().st_size
    raw = sum(p.stat().st_size for job in JOBS if job.exists() for p in job.rglob('*') if p.is_file())
    return code, raw


def check_budget(visible, free, memory, code, raw):
    if not (0 <= code <= 131072 and 0 <= raw <= 65536): raise ValueError('Complete native phase cap')
    remaining = 131072-code+65536-raw
    if visible+2*1024**2+remaining >= 1024**3 or free-2*1024**2-remaining <= 1024**3 or memory < 6*1024**3:
        raise ValueError('Project/free/memory floors including complete remaining phase')


def resources():
    if sha(ROOT/PHASE) != PHASE_SHA: raise ValueError('Resource phase changed')
    visible = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free
    memory = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    code, raw = phase_usage(); check_budget(visible, free, memory, code, raw)
    return {'project_bytes': visible, 'root_free_bytes': free, 'MemAvailable_bytes': memory,
            'complete_code_bytes': code, 'combined_raw_bytes': raw}


def prior_helpers():
    if sha(PRIOR) != PRIOR_SHA: raise ValueError('Reviewed prior driver changed')
    spec = importlib.util.spec_from_file_location('prior_native_helpers', PRIOR)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def fresh_directory(path):
    if path.exists() or path.is_symlink(): raise FileExistsError('Fresh directory required')
    path.mkdir(mode=0o700)


def save_raw(path, trace, observations):
    with (path/'trace.npz').open('xb') as stream: np.savez_compressed(stream, values=trace)
    with (path/'observations.json').open('x') as stream: json.dump(observations, stream, allow_nan=False)


def assess(trace):
    if trace.shape != (len(GRID), 3) or not np.isfinite(trace).all() or not np.array_equal(trace[:, 0], GRID):
        raise ValueError('Exact finite toy grid/schema required')
    g = trace[:, 1]; expected = np.where(GRID < 60, 3., 10.)
    if g[0] not in (2.8, 3.) or g[4] not in (3., 10.): raise ValueError('Unexpected exact-endpoint convention')
    if not np.array_equal(g[[1, 2, 3, 5, 6, 7]], expected[[1, 2, 3, 5, 6, 7]]):
        raise ValueError('Wrong open-interval event assignment')
    analytic = 3*np.minimum(GRID, 60)+10*np.maximum(GRID-60, 0)
    error = float(np.max(np.abs(trace[:, 2]-analytic)))
    if error > CRITERIA['integral_atol']: raise ValueError('Piecewise integral disagrees')
    return {'t0_glucose': float(g[0]), 't60_glucose': float(g[4]), 'piecewise_integral_max_absolute_error': error}


def worker(plan_path, expected):
    plan = json.loads(plan_path.read_text()); require_frozen(plan); authenticate(plan_path, expected, plan)
    old = prior_helpers(); old.require_worker_directory(JOB)
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10)); resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536)); os.umask(0o077)
    with (JOB/'toy.xml').open('x') as stream: stream.write(TOY_XML)
    import roadrunner  # First native call, after frozen and fresh-path guards.
    engine = roadrunner.RoadRunner(TOY_XML); engine.setIntegrator('cvode')
    engine.integrator.relative_tolerance = CRITERIA['rtol']; engine.integrator.absolute_tolerance = CRITERIA['atol']
    engine.integrator.stiff = True; engine.integrator.variable_step_size = False
    engine.integrator.maximum_num_steps = CRITERIA['maximum_num_steps']
    observations = {'before_simulation': float(engine['[glc_ext]']), 'engine_time_before': float(engine.model.getTime())}
    trace = np.array(engine.simulate(times=GRID.tolist(), selections=['time', '[glc_ext]', 'integral']), copy=True, dtype=float)
    save_raw(JOB, trace, observations)  # Raw results precede every numerical assessment.
    checked = assess(trace); checked['observations'] = observations
    authenticate(plan_path, expected, plan)
    with (JOB/'worker_result.json').open('x') as stream: json.dump(checked, stream)


def run(plan_path, expected):
    plan = json.loads(plan_path.read_text()); require_frozen(plan); authenticate(plan_path, expected, plan)
    if RESULT.exists() or RESULT.is_symlink(): raise FileExistsError('Fresh result required')
    before = resources(); fresh_directory(JOB); os.sched_setaffinity(0, {0})
    helpers = prior_helpers(); supervisor = helpers.load_supervisor(); peak = [0]
    report = {'schema': 'vhcell.pancreas_event_contract.v2', 'passed': False, 'protocol_sha256': expected,
              'resources_before': before, 'biological_model_execution': False}
    env = {'LD_LIBRARY_PATH': str(Path(sys.base_prefix)/'lib'), 'OPENBLAS_NUM_THREADS': '1',
           'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1',
           'PYTHONNOUSERSITE': '1', 'TMPDIR': str(JOB)}
    if 'HOME' in os.environ: env['HOME'] = os.environ['HOME']
    try:
        def probe():
            resources(); peak[0] = max(peak[0], helpers.aggregate_rss(supervisor.owned_descendants()))
            if peak[0] > LIMITS['RSS_bytes']: raise MemoryError('Owned aggregate RSS cap')
        command = ['/usr/bin/env']+[k+'='+v for k,v in env.items()]+[sys.executable, str(Path(__file__)), '--worker', '--plan', str(plan_path), '--plan-sha256', expected]
        report['supervisor'] = supervisor.supervised(command, JOB/'worker.log', wall_seconds=15, grace_seconds=5, log_cap=4096, probe=probe)
        report['peak_RSS_bytes'] = peak[0]
        report['child_peak_RSS_bytes'] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024
        if not report['supervisor']['passed']: raise RuntimeError('Synthetic worker failed; retain raw')
        if report['child_peak_RSS_bytes'] > LIMITS['RSS_bytes']: raise MemoryError('Post-exit child RSS cap')
        report['checks'] = json.loads((JOB/'worker_result.json').read_text()); report['passed'] = True
    except Exception as error: report['error'] = type(error).__name__+': '+str(error)
    finally:
        report['artifacts'] = {str(p.relative_to(ROOT)): {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in JOB.rglob('*') if p.is_file()}
        try: authenticate(plan_path, expected, plan); report['resources_after'] = resources()
        except Exception as error: report.update(passed=False, final_guard_error=str(error))
        body = (json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n').encode()
        if phase_usage()[0]+len(body) > 131072: raise ValueError('Result exceeds native code phase')
        with RESULT.open('xb') as stream: stream.write(body)
    print(json.dumps({'passed': report['passed'], 'result': str(RESULT), 'sha256': sha(RESULT)}))
    if not report['passed']: raise SystemExit(1)


def prepare(destination):
    import libsbml  # Static syntax/trigger comparison, no kinetic execution.
    document = libsbml.readSBMLFromString(TOY_XML)
    document.checkConsistency()
    if document.getNumErrors(): raise ValueError('Toy XML failed static consistency')
    event_profile = []
    for event in document.getModel().getListOfEvents():
        trigger = event.getTrigger()
        event_profile.append({'id': event.getId(), 'trigger': libsbml.formulaToL3String(trigger.getMath()),
            'initialValue': trigger.getInitialValue(), 'persistent': trigger.getPersistent(),
            'useValuesFromTriggerTime': event.getUseValuesFromTriggerTime(),
            'delay': event.isSetDelay(), 'priority': event.isSetPriority(),
            'assignments': {a.getVariable(): libsbml.formulaToL3String(a.getMath()) for a in event.getListOfEventAssignments()}})
    if event_profile != json.loads((ROOT/'results/pancreas_static_readiness_v1.json').read_text())['events']:
        raise ValueError('Toy must preserve both exact source triggers/flags/assignment expressions')
    wrapper = '.venv/lib/python3.11/site-packages/roadrunner/roadrunner.py'
    if 'return _roadrunner.ExecutableModel_getTime(self)' not in (ROOT/wrapper).read_text():
        raise ValueError('Verified ExecutableModel.getTime wrapper declaration required')
    names = [wrapper, 'scripts/run_pancreas_event_contract_v2.py', 'tests/test_pancreas_event_contract_v2.py',
             'docs/PANCREAS_NUMERICAL_PLAN.md', PHASE, 'scripts/run_sonntag_baseline_v1.py',
             'scripts/supervise_lm_payloads.py', 'results/pancreas_static_readiness_v1.json',
             'results/pancreas_static_owner_correction_v1.json',
             'scripts/run_pancreas_event_contract_v1.py', 'tests/test_pancreas_event_contract.py',
             'models/pancreas_event_contract_draft_v1.json', 'models/pancreas_event_contract_protocol_v1.json',
             'results/pancreas_event_contract_v1.json', 'results/pancreas_event_contract_root_review_v1.json',
             'results/pancreas_event_contract_peer_review_v1.json',
             'code_history/review_pancreas_event_contract_v1_root.py',
             'code_history/review_pancreas_event_contract_v1_metabolism.py',
             'runs/pancreas_event_contract_v1/worker.log', 'runs/pancreas_event_contract_v1/toy.xml']
    plan = controls('DRAFT'); plan.update(input_sha256={n: sha(ROOT/n) for n in names},
        packages={n: version(n) for n in ('libroadrunner', 'python-libsbml', 'numpy')},
        resources_at_preparation=resources(), root_is_sole_launcher=True, exact_source_event_profile=event_profile,
        supersedes_failed_v1='Only native clock accessor changes: engine.time -> engine.model.getTime(); original failure immutable',
        shared_code_phase_forecast={'v1_actual': 44199, 'v2_driver_tests_draft_final_reviews_result_upper': 42000,
            'future_native_driver_tests_draft_final_reviews_result_closure_upper': 44000,
            'total_upper': 130199, 'cap': 131072},
        scope='Synthetic source-like event timing only; no pancreatic kinetic equations or native biological model calls',
        expected_ambiguous_endpoints={'t0': [2.8, 3.], 't60': [3., 10.]},
        integral_oracle='3*min(t,60)+10*max(t-60,0); postevent glucose3/10 on open intervals')
    with destination.open('x') as stream: json.dump(plan, stream, separators=(',', ':')); stream.write('\n')
    print(json.dumps({'draft': str(destination), 'sha256': sha(destination), 'native_calls': 0}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--prepare', type=Path); p.add_argument('--plan', type=Path)
    p.add_argument('--plan-sha256'); p.add_argument('--worker', action='store_true'); a = p.parse_args()
    if a.prepare: prepare(a.prepare)
    elif a.plan and a.plan_sha256: worker(a.plan, a.plan_sha256) if a.worker else run(a.plan, a.plan_sha256)
    else: p.error('Prepare or exact frozen protocol/hash required')

"""Register/run unchanged human RBC MA equations in source coordinates only."""
import argparse
from datetime import datetime,timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import resource
import shutil
import time

import numpy as np
from vhcell.rbc_numerics import parse_source,replay_rates,concentration_rhs,comparison_error

ROOT=Path(__file__).resolve().parents[1]
PRIVATE=Path('/run/user/1000/vhcell-rbc-source-xuruoe30')
SOURCE=PRIVATE/'masspy_784bda55a745/WholeCellRBC_MA_Rates.xml'
JSON_SOURCE=SOURCE.with_suffix('.json')
XML_SHA='2c75bdcc2cffd8abc1a6fad60c6699a9ead7a39e965c189bf60260c5e6f6428d'
JSON_SHA='c2d53e7ad23d735d9102c2603c063f3ebe5db32df18e89ccfeac37bbbcb52c15'
PHASE='results/resource_budget_phase_v4.json'
PHASE_SHA='ae60cddd74f01eff9e15a57dfd382d2a8f022bece7686d2fcb6264020f2c1e73'
PULSE={'M_atp_c':-.1,'M_adp_c':.1,'M_pi_c':.1}
TIME_GRID={'start':0.0,'end':1.0,'samples':101,'unit_label':'source_time'}
LIMITS={'CPU_affinity_count':1,'CPU_seconds':115,'external_wall_seconds':120,'external_kill_after_seconds':5,
        'maximum_trace_array_bytes':1024**2,'maximum_private_trace_bytes':1024**2,
        'maximum_durable_job_bytes':128*1024,'maximum_private_prefix_bytes':16*1024**2,
        'maximum_project_path_visible_bytes':1024**3,'minimum_filesystem_free_bytes':1024**3}
CRITERIA={'standard_rtol':1e-9,'standard_atol':1e-14,'tight_rtol':1e-11,'tight_atol':1e-16,
          'state_comparison_atol':1e-10,'state_comparison_rtol':1e-5,
          'rate_comparison_atol':1e-10,'rate_comparison_gross_rtol':1e-7,
          'replay_atol':1e-12,'replay_gross_rtol':1e-10,
          'inventory_atol':1e-10,'inventory_rtol':1e-8,'JSON_atol':5e-14,'JSON_rtol':5e-14,'maximum_num_steps':200000}
DEPENDENCIES=[str(SOURCE),str(JSON_SOURCE),'scripts/run_rbc_ma_reference_v2.py','src/vhcell/rbc_numerics.py',
 'tests/test_rbc_numerics.py','tests/test_rbc_ma_run_v2.py','scripts/run_python.py','src/vhcell/__init__.py',
 'requirements.lock.txt','pyproject.toml',PHASE,'results/masspy_rbc_source_acquisition_v1.json',
 'results/masspy_rbc_static_audit_v1.json','results/rbc_masspy_candidate_metadata_v1.json','results/masspy_rbc_units_lineage_v1.json']
CONDITIONS=['baseline_standard','baseline_tight','pulse_standard','pulse_tight']
HISTORY='results/rbc_ma_v1_preservation_v1.json'
HISTORY_SHA='58268cc44e6b9c6f48f302082165125f2115d943e9e555598472a70042b5a7a4'
POOLS={'NAD_pair':['M_nad_c','M_nadh_c'],'NADP_pair':['M_nadp_c','M_nadph_c']}


def digest(raw):return hashlib.sha256(raw).hexdigest()


def path_for(name):
    path=Path(name) if Path(name).is_absolute() else ROOT/name
    allowed_absolute=path in {SOURCE,JSON_SOURCE}
    if Path(name).is_absolute() and not allowed_absolute and path.is_relative_to(PRIVATE/'ma_reference_v1'):
        history=(ROOT/HISTORY).read_bytes()
        if digest(history)!=HISTORY_SHA:raise ValueError('Immutable v1 preservation receipt required')
        allowed_absolute=str(path) in json.loads(history)['preserved_input_and_artifact_sha256']
    if path.is_symlink() or (Path(name).is_absolute() and not allowed_absolute) or (not Path(name).is_absolute() and not path.resolve().is_relative_to(ROOT)):
        raise ValueError('Explicit registered source or project-local nonalias path required')
    return path


def authenticate(pins):
    for name,expected in pins.items():
        if digest(path_for(name).read_bytes())!=expected:raise ValueError('Input identity changed: '+name)


def dependencies():
    history=path_for(HISTORY).read_bytes()
    if digest(history)!=HISTORY_SHA:raise ValueError('Immutable v1 preservation receipt required')
    preserved=json.loads(history)['preserved_input_and_artifact_sha256']
    authenticate(preserved)
    return list(dict.fromkeys(DEPENDENCIES+[HISTORY]+list(preserved)))


def usage():
    authenticate({PHASE:PHASE_SHA});phase=json.loads(path_for(PHASE).read_text())
    visible=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file());free=shutil.disk_usage(ROOT).free
    private=sum(p.stat().st_size for p in PRIVATE.rglob('*') if p.is_file())
    if visible+phase['reserved_future_output_bytes']>=LIMITS['maximum_project_path_visible_bytes'] or free-LIMITS['maximum_durable_job_bytes']<=LIMITS['minimum_filesystem_free_bytes'] or private+LIMITS['maximum_private_trace_bytes']>LIMITS['maximum_private_prefix_bytes']:
        raise ValueError('Project/filesystem/private trace budgets failed')
    return {'project_path_visible_bytes':visible,'filesystem_free_bytes':free,'private_prefix_bytes':private}


def initials(model,pulse):
    values={sid:spec['initial'] for sid,spec in model['species'].items()}
    if pulse:
        for sid,delta in PULSE.items():
            if sid not in values or sid in model['boundary'] or values[sid]+delta<=0:raise ValueError('Positive dynamic source pulse coordinates required')
            values[sid]+=delta
    return values


def source_profile():
    authenticate({str(SOURCE):XML_SHA,str(JSON_SOURCE):JSON_SHA})
    model=parse_source(SOURCE.read_bytes());matching=json.loads(JSON_SOURCE.read_text())
    if len(model['dynamic'])!=107 or len(model['boundary'])!=62 or len(model['reactions'])!=143 or set(model['compartments'].values())!={1.0} or matching['units']!=[]:
        raise ValueError('Exact static MA source profile required')
    byid={x['id']:x for x in matching['metabolites']};maximum=0.0
    if set(model['species'])!={'M_'+sid for sid in byid}:raise ValueError('Exact matching JSON species IDs required')
    for sid,spec in model['species'].items():
        value=byid[sid[2:]]['_initial_condition'];error=abs(spec['initial']-value)/(CRITERIA['JSON_atol']+CRITERIA['JSON_rtol']*abs(value))
        maximum=max(maximum,error)
    if maximum>1:raise ValueError('XML/JSON initial-value agreement failed')
    for ids in POOLS.values():
        if any(sid not in model['dynamic'] for sid in ids):raise ValueError('Dynamic native cofactor pair required')
        for rid in model['reactions']:
            if sum(model['stoichiometry'][rid].get(sid,0) for sid in ids)!=0:raise ValueError('Exact source cofactor pool invariant failed')
    initials(model,True)
    return model,maximum


def validate_plan(plan):
    if (plan.get('schema_version')!=1 or plan.get('status')!='FROZEN_FOR_REVIEW_NOT_EXECUTED' or plan.get('source_sha256')!=XML_SHA
        or plan.get('JSON_sha256')!=JSON_SHA or plan.get('limits')!=LIMITS or plan.get('criteria')!=CRITERIA or plan.get('time_grid')!=TIME_GRID
        or plan.get('conditions')!=CONDITIONS or not plan.get('input_sha256') or plan.get('physical_units_inferred') is not False or plan.get('pulse')!=PULSE):
        raise ValueError('Exact source-coordinate registration/limits/criteria required')


def prepare(output):
    resources=usage();model,error=source_profile();pins={name:digest(path_for(name).read_bytes()) for name in dependencies()};authenticate(pins)
    plan={'schema_version':1,'status':'FROZEN_FOR_REVIEW_NOT_EXECUTED','registered_utc':datetime.now(timezone.utc).isoformat(),
        'source_sha256':XML_SHA,'JSON_sha256':JSON_SHA,'input_sha256':pins,'limits':LIMITS,'criteria':CRITERIA,'time_grid':TIME_GRID,
        'physical_units_inferred':False,'pulse':PULSE,'conditions':CONDITIONS,
        'resources_before':resources,'JSON_initial_agreement_normalized_error':error,
        'packages':{name:version(name) for name in ['libroadrunner','python-libsbml','numpy']},
        'scope':'Unchanged MA source equations; numeric source_time/source_concentration coordinates only. No mM/hour, cell volumes, counts, chemical closure, physiological validation,2017 equivalence or MCF10A transfer.',
        'counterfactual':'One initial ATP -0.1 /ADP +0.1/Pi +0.1 source-coordinate pulse, positive dynamic pools only. Water/H implicitly buffered; no finite-atom/charge or closed-energy assertion.',
        'checks':['All107states and143rates finite; states nonnegative without clipping;62fixed species unchanged.',
                  'DirectXML all143 rate replay at every retained state, plus initial107 concentration RHS with volume division and cancellation-aware scales.',
                  'Exact source NAD/NADP stoichiometry and all-time inventories; free adenylate sum is open and not enforced.',
                  'All-state standard/tight agreement; all-rate standard/tight normalized against gross XML activity plus reported net errors.',
                  'All input/approval hashes before/after; raw arrays<=1MiB private, durable job<=128KiB; sourcefiles unchanged.'],
        'execution_gate':'Root conditional authorization after independent protocol/source/tests/budget PASS; no JIT/ODE during preparation.',
        'RoadRunner_JIT_ODE_calls_during_preparation':0,
        'prior_failed_protocol_sha256':'94cc51c002217eaecb8d38bfa86969974e0a225777baa0da571d04b11714f2e6',
        'prior_failure_diagnostic_sha256':'cd4381cf7a1d4572665cab6416887cb308594a5d6508671f0aed5708af5b5a8b',
        'sole_numerical_change':'Standard/tight rtol1e-9/1e-11,atol1e-14/1e-16. ALL acceptance criteria, time grid, source kinetics, initial pulse and units are unchanged. V1 remains failed and immutable.'}
    validate_plan(plan)
    with path_for(output).open('x') as stream:json.dump(plan,stream,indent=2,allow_nan=False);stream.write('\n')
    return {'protocol':output,'sha256':digest(path_for(output).read_bytes()),'native_calls':0}


def scaled_error(actual,expected,activity,atol,rtol):
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():raise ValueError('Finite numerical arrays required')
    return float(np.max(np.abs(actual-expected)/(atol+rtol*np.maximum(np.abs(expected),activity))))


def run_condition(rr_module,raw,model,pulse,tight,trace_path):
    rr=rr_module.RoadRunner(raw.decode());species=list(rr.model.getFloatingSpeciesIds());rates=list(rr.model.getReactionIds())
    native_rates_order=rates;rates=list(model['reactions'])
    if set(species)!=set(model['dynamic']) or set(native_rates_order)!=set(rates):raise ValueError('Exact native state/rate ownership required')
    rate_indices=[native_rates_order.index(rid) for rid in rates]
    values=initials(model,pulse);rr.model.setFloatingSpeciesConcentrations(np.asarray([values[sid] for sid in species]))
    actual_initial=np.asarray(rr.model.getFloatingSpeciesConcentrations())
    if not np.array_equal(actual_initial,np.asarray([values[sid] for sid in species])):raise ValueError('Native concentration initialization changed source coordinates')
    replay,activity=replay_rates(model,values);rhs,gross=concentration_rhs(model,replay,activity,species)
    native_rates=np.asarray(rr.model.getReactionRates())[rate_indices];native_rhs=np.asarray(rr.model.getFloatingSpeciesConcentrationRates())
    initial_rate_error=scaled_error(native_rates,replay,activity,CRITERIA['replay_atol'],CRITERIA['replay_gross_rtol'])
    initial_rhs_error=scaled_error(native_rhs,rhs,gross,CRITERIA['replay_atol'],CRITERIA['replay_gross_rtol'])
    if max(initial_rate_error,initial_rhs_error)>1:raise ValueError(f'Direct XML initial replay failed: rate={initial_rate_error},RHS={initial_rhs_error}')
    rr.setIntegrator('cvode');rr.integrator.relative_tolerance=CRITERIA['tight_rtol' if tight else 'standard_rtol'];rr.integrator.absolute_tolerance=CRITERIA['tight_atol' if tight else 'standard_atol'];rr.integrator.stiff=True;rr.integrator.variable_step_size=False;rr.integrator.maximum_num_steps=CRITERIA['maximum_num_steps']
    selected=['time']+['['+sid+']' for sid in species]+rates
    trace=np.array(rr.simulate(0,1,101,selections=selected),dtype=float,copy=True)
    if trace.shape!=(101,251) or trace.nbytes>LIMITS['maximum_trace_array_bytes']:raise ValueError('Registered trace shape/size required')
    # Retain the raw bounded counterexample before any numerical acceptance
    # check; failed trajectories are evidence and are never clipped.
    np.savez_compressed(trace_path,time=trace[:,0],concentrations=trace[:,1:108],reaction_rates=trace[:,108:],species=np.asarray(species),reactions=np.asarray(rates),initial_concentration_rhs=native_rhs);os.chmod(trace_path,0o600)
    requested=np.linspace(TIME_GRID['start'],TIME_GRID['end'],TIME_GRID['samples'])
    if not np.allclose(trace[:,0],requested,rtol=0,atol=3e-15) or not np.all(np.diff(trace[:,0])>0):raise ValueError('Registered source-time grid required')
    if not np.isfinite(trace).all() or np.min(trace[:,1:108])<0:raise ValueError('Finite nonnegative unclipped source states required')
    boundary_ids=list(rr.model.getBoundarySpeciesIds());boundary=np.asarray(rr.model.getBoundarySpeciesConcentrations())
    if set(boundary_ids)!=set(model['boundary']) or not np.array_equal(boundary,np.asarray([values[sid] for sid in boundary_ids])):raise ValueError('Fixed source boundary species changed')
    maximum_replay=0.0;inventory_error=0.0
    for row in trace:
        concentrations=dict(zip(species,row[1:108]));predicted,gross_rates=replay_rates(model,concentrations)
        maximum_replay=max(maximum_replay,scaled_error(row[108:],predicted,gross_rates,CRITERIA['replay_atol'],CRITERIA['replay_gross_rtol']))
        for ids in POOLS.values():
            reference=math.fsum(values[sid]*model['species'][sid]['volume'] for sid in ids)
            observed=math.fsum(concentrations[sid]*model['species'][sid]['volume'] for sid in ids)
            inventory_error=max(inventory_error,abs(observed-reference)/(CRITERIA['inventory_atol']+CRITERIA['inventory_rtol']*abs(reference)))
    if max(maximum_replay,inventory_error)>1:raise ValueError(f'Retained check failed: rate={maximum_replay},inventory={inventory_error}')
    return trace,species,rates,{'initial_rate_replay_error':initial_rate_error,'initial_RHS_replay_error':initial_rhs_error,
        'all_time_all_rate_replay_error':maximum_replay,'cofactor_inventory_error':inventory_error,
        'minimum_state':float(np.min(trace[:,1:108])),'initial_RHS_max_absolute':float(np.max(np.abs(rhs))),
        'fixed_species_preserved':len(boundary_ids),'negative_states_clipped':0}


def _run(protocol,protocol_sha,output):
    authenticate({protocol:protocol_sha});plan=json.loads(path_for(protocol).read_text());validate_plan(plan)
    if set(plan['input_sha256'])!=set(dependencies()):raise ValueError('Exact complete runtime pins required')
    authenticate(plan['input_sha256']);before=usage();model,json_error=source_profile()
    if plan['packages']!={name:version(name) for name in plan['packages']}:raise ValueError('Registered package versions changed')
    destination=path_for(output);private=PRIVATE/'ma_reference_v2'
    if destination.exists() or private.exists():raise ValueError('Fresh durable/private run paths required')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});resource.setrlimit(resource.RLIMIT_CPU,(115,120))
    started=time.monotonic();destination.mkdir();private.mkdir(mode=0o700)
    # Import only after every source/protocol/package/budget guard. No MASSpy,
    # COBRApy installation or optimization path is involved.
    import roadrunner
    traces={};metrics={};raw=SOURCE.read_bytes();common_species=common_rates=None
    for name in plan['conditions']:
        trace,species,rates,checked=run_condition(roadrunner,raw,model,name.startswith('pulse'),name.endswith('tight'),private/(name+'.npz'))
        if common_species is not None and (species!=common_species or rates!=common_rates):raise ValueError('Native output ordering changed between conditions')
        common_species,common_rates=species,rates;traces[name]=trace;metrics[name]=checked
        if sum(x.nbytes for x in traces.values())>LIMITS['maximum_trace_array_bytes']:raise ValueError('Trace-array budget exceeded')
    comparisons={}
    for context in ['baseline','pulse']:
        a,b=traces[context+'_standard'],traces[context+'_tight']
        state_error=comparison_error(a[:,0],a[:,1:108],b[:,0],b[:,1:108],atol=CRITERIA['state_comparison_atol'],rtol=CRITERIA['state_comparison_rtol'])
        rate_error=0.;net_max_absolute=0.
        for row_a,row_b in zip(a,b):
            _,gross_a=replay_rates(model,dict(zip(common_species,row_a[1:108])));_,gross_b=replay_rates(model,dict(zip(common_species,row_b[1:108])))
            rate_error=max(rate_error,scaled_error(row_a[108:],row_b[108:],np.maximum(gross_a,gross_b),CRITERIA['rate_comparison_atol'],CRITERIA['rate_comparison_gross_rtol']))
            net_max_absolute=max(net_max_absolute,float(np.max(np.abs(row_a[108:]-row_b[108:]))))
        if max(state_error,rate_error)>1:raise ValueError(f'{context} convergence failed: state={state_error},rate={rate_error}')
        comparisons[context]={'all_state_error':state_error,'all_rate_gross_scaled_error':rate_error,'net_rate_max_absolute_difference':net_max_absolute}
    artifacts={}
    for name,trace in traces.items():
        p=private/(name+'.npz');artifacts[str(p)]={'sha256':digest(p.read_bytes()),'bytes':p.stat().st_size}
    if sum(x['bytes'] for x in artifacts.values())>LIMITS['maximum_private_trace_bytes']:raise ValueError('Private trace budget exceeded')
    authenticate(plan['input_sha256']);authenticate({protocol:protocol_sha});after=usage()
    checked={'passed':True,'protocol_sha256':protocol_sha,'input_sha256':plan['input_sha256'],'packages':plan['packages'],
        'species_order':common_species,'reaction_order':common_rates,'conditions':metrics,'convergence':comparisons,
        'trace_artifacts':artifacts,'trace_array_bytes':sum(x.nbytes for x in traces.values()),'resources_before':before,'resources_after':after,
        'elapsed_seconds':time.monotonic()-started,'maximum_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'physical_units_inferred':False,'source_coordinate_diagnostics_only':True,'chemical_closure_claimed':False,
        'JSON_initial_agreement_error':json_error,'MCF10A_parameter_transfer':False}
    encoded=(json.dumps(checked,indent=2,allow_nan=False)+'\n').encode()
    if len(encoded)>32768:raise ValueError('Compact summary limit exceeded')
    with (destination/'summary.json').open('xb') as stream:stream.write(encoded)
    return {'passed':True,'summary':output+'/summary.json','sha256':digest(encoded)}


def run(protocol,protocol_sha,output):
    destination=path_for(output);private=PRIVATE/'ma_reference_v2'
    # Reject reuse before entering the failure recorder, so no previous run
    # can be changed or relabeled by an accidental second invocation.
    if destination.exists() or private.exists():raise ValueError('Fresh durable/private run paths required')
    try:return _run(protocol,protocol_sha,output)
    except Exception as error:
        pins_match=False
        try:
            authenticate({protocol:protocol_sha});plan=json.loads(path_for(protocol).read_text());authenticate(plan['input_sha256']);pins_match=True
        except Exception:pass
        destination.mkdir(exist_ok=True)
        failure={'passed':False,'error_type':type(error).__name__,'error':str(error),'protocol_sha256':protocol_sha,
            'input_and_protocol_pins_match_after_failure':pins_match,'physical_units_inferred':False,
            'private_counterexample_artifacts':{str(p):{'sha256':digest(p.read_bytes()),'bytes':p.stat().st_size} for p in private.glob('*.npz')} if private.exists() else {}}
        with (destination/'failure.json').open('x') as stream:json.dump(failure,stream,indent=2,allow_nan=False);stream.write('\n')
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    prep=commands.add_parser('prepare');prep.add_argument('--output',required=True)
    exe=commands.add_parser('run')
    for option in ['protocol','protocol-sha','output']:exe.add_argument('--'+option,required=True)
    args=parser.parse_args();print(json.dumps(prepare(args.output) if args.command=='prepare' else run(args.protocol,args.protocol_sha,args.output)))

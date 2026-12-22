#!/usr/bin/env python3
"""Prepare an exact, explicitly uncalibrated source-coordinate AMPK reference."""
import argparse
import ast
import hashlib
import importlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import resource
import sys
import sysconfig
import time

ROOT=Path('/home/ubuntu/virtual-human-cell')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from vhcell.ampk_reference import extract_reference,validate_profile_order,FLUXES
from vhcell.ampk_source_audit import weighted_balance
from vhcell.ampk_cpu_contract import helper_definition, runtime_paths, ReadOnlyReuseFinder, SolverCallObserver
from stage_ampk_cpu_runtime import authenticate as verify_metadata_sources_and_shared_reuse

SCHEMA='ampk_source_coordinate_reference_v1'
CACHE=Path('/home/ubuntu/.cache/vhcell-ampk-recovery-v1')
PRIVATE=CACHE/'reference_v1'
BOUNDS={'CPU_affinity':[0],'CPU_seconds':120,'child_wall_seconds':210,
    'whole_wall_seconds':240,'kill_after_seconds':5,'RSS_bytes':2*1024**3,
    'minimum_MemAvailable_bytes':6*1024**3,'minimum_root_free_bytes':1024**3,
    'private_reference_bytes':4*1024**2,'joint_cache_bytes':512*1024**2,
    'complete_code_phase_bytes':256*1024,'durable_raw_bytes':256*1024,
    'core_limits':[0,0]}
ENVIRONMENT={'JAX_PLATFORMS':'cpu','JAX_ENABLE_X64':'True',
    'JAX_ENABLE_COMPILATION_CACHE':'False','CUDA_VISIBLE_DEVICES':'',
    'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
CONDITIONS={'standard':{'rtol':1e-7,'atol':1e-10},'tight':{'rtol':1e-9,'atol':1e-12}}
SOLVER={'dt0':1e-10,'n_chekpoints':1000,'pcoeff':.3,'icoeff':.4,'dcoeff':0.,'max_steps':30000000}
CRITERIA={'state_floor':-1e-9,'ADP_minimum':0.,'state_abs':1e-8,'state_rel':1e-5,
    'flux_abs':1e-8,'flux_rel':1e-5,'pool_abs':1e-8,'pool_rel':1e-7,
    'identity_abs':1e-12,'identity_rel':1e-10,'flux_scale':'max(abs(positive)+abs(negative))'}
INPUT_NAMES=['scripts/run_ampk_reference.py','scripts/launch_ampk_reference.py',
    'scripts/run_ampk_reference.sh','tests/test_ampk_reference.py','tests/test_ampk_reference_worker.py',
    'src/vhcell/ampk_reference.py','src/vhcell/ampk_reference_validation.py',
    'tests/test_ampk_reference_validation.py','src/vhcell/ampk_source_audit.py',
    'src/vhcell/ampk_cpu_contract.py','src/vhcell/__init__.py',
    'scripts/stage_ampk_cpu_runtime.py','scripts/stage_lm_payloads.py',
    'scripts/supervise_lm_payloads.py','scripts/run_python.py','requirements.lock.txt',
    'results/ampk_source_recovery_v1.json','results/ampk_source_recovery_completed_v1.json',
    'results/ampk_rev1_static_source_audit_v1.json',
    'runs/ampk_runtime_recovery_v1/summary.json','runs/ampk_runtime_recovery_v1_exit.json',
    'results/ampk_runtime_recovery_saved_independent_review_v1.json',
    'results/ampk_cpu_runtime_metadata_v2.json','results/ampk_cpu_runtime_solver_overlay_v1.json',
    'models/ampk_cpu_runtime_stage_v1.json',
    'runs/ampk_cpu_contract_v1/summary.json','results/ampk_cpu_contract_saved_independent_review_v1.json',
    'results/resource_budget_phase_v5.json','docs/AMPK_SOURCE_COORDINATE_REFERENCE.md',
    'code_history/ampk_reference_prelaunch_diagnostics_v1.zip']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):return json.loads(Path(path).read_text())


def source_profile():
    recovered=read(ROOT/'results/ampk_source_recovery_v1.json')
    if recovered.get('passed') is not True:raise ValueError('Accepted source recovery required')
    records={row['role']:row for row in recovered['entries']}
    if set(records)!={'model','parameters','metabolism','utility','caller','license'}:
        raise ValueError('Exact six source roles required')
    pins=[{'role':row['role'],'path':row['recovered_path'],'sha256':row['sha256']}
          for row in recovered['entries']]
    for row in pins:
        if Path(row['path']).parent!=CACHE/'source':raise ValueError('Explicit recovered source mapping required')
        if sha(row['path'])!=row['sha256']:raise ValueError('Exact source profile changed')
    caller=ast.parse(Path(records['caller']['recovered_path']).read_bytes())
    calcium=[node for node in ast.walk(caller) if isinstance(node,ast.Assign)
        and any(isinstance(target,ast.Name) and target.id=='ca_stress' for target in node.targets)]
    if len(calcium)!=1 or ast.unparse(calcium[0].value)!='jnp.array([args.ca_stress])':
        raise ValueError('Exact source caller singleton calcium expression required')
    model=records['model']
    info=extract_reference(Path(model['recovered_path']).read_bytes(),model['sha256'])
    profile=read(records['parameters']['recovered_path']);ck=read(records['metabolism']['recovered_path'])
    validate_profile_order(info,profile,ck)
    if (len(info['state_order'])!=19 or len(info['parameter_order'])!=27
            or len(info['constructor_order'])!=18 or info['flux_order']!=FLUXES):
        raise ValueError('Exact19/27/18/29 source shape/order required')
    if any(value<0 for value in profile['init_conds'].values()):raise ValueError('Negative source initial state')
    if any(value<=0 for mapping in [profile['nominal_params'],ck['metab_params_basal'],ck['metab_params_stress']]
           for value in mapping.values()):raise ValueError('Positive literal source rates/domain constants required')
    if not 0<=profile['init_conds']['PCr']<=ck['metab_params_basal']['TCr']:
        raise ValueError('Initial source creatine domain')
    changes=[key for key in info['constructor_order'] if ck['metab_params_basal'][key]!=ck['metab_params_stress'][key]]
    if changes!=['kGly'] or ck['metab_params_stress']['kGly']!=ck['metab_params_basal']['kGly']/100:
        raise ValueError('Only exact source glycolysis/100 stress is supported')
    pools={
        'AXP':{name:1 for name in ['AMP','ADP','ATP','AMP_AMPK','ADP_AMPK','ATP_AMPK','AMP_pAMPK','ADP_pAMPK','ATP_pAMPK']},
        'AMPK':{name:1 for name in ['AMPK','pAMPK','AMP_AMPK','ADP_AMPK','ATP_AMPK','AMP_pAMPK','ADP_pAMPK','ATP_pAMPK']},
        'reporter':{'AMPKAR':1,'pAMPKAR':1},'CaM':{'CaM':1,'CaCaM':1},
        'CaMKK':{'CaMKK':1,'CaMKK_act':1},'formal_Ca':{'Ca':1,'CaCaM':1}}
    for weights in pools.values():
        if weighted_balance(info['derivative_coefficients'],weights):raise ValueError('Source formal inventory changed')
    metadata={key:value for key,value in info.items() if key not in ['class_node','flux_node']}
    metadata.update({'repository':'natejlinden/AMPK','commit':'71513c063dee2e985c024099f44586be403dfc7d',
        'source_pins':pins,'profile_key':'nominal_params','initials':profile['init_conds'],
        'nominal_parameters':profile['nominal_params'],'metabolism':ck,'pools':pools,
        'unity_modulators':{name:profile['nominal_params'][name] for name in ['alphaLKB1','alphaPP','betaAMP']},
        'calcium_reset_singleton':[.25],'calcium_state_index':info['state_order'].index('Ca'),
        'basal_source_horizon':1000.,'diagnostic_stress_times':[0.,.001,.01,.1,.5,1.,2.,5.]+[float(i) for i in range(10,601,10)],
        'physical_units_assigned':False,'original_class_RHS_or_utility_calls':0,
        'status':'SOURCE_COORDINATE_LITERAL_NOMINAL_NOT_CALIBRATED_OR_PUBLICATION_EQUIVALENCE'})
    return info,metadata


def authenticate(plan):
    """Authenticate actual source/runtime/shared bytes before any activation."""
    if set(plan['input_sha256'])!=set(INPUT_NAMES):raise ValueError('Complete exact dependency pins required')
    for name,expected in plan['input_sha256'].items():
        if sha(ROOT/name)!=expected:raise ValueError('Reference input changed: '+name)
    info,profile=source_profile()
    if profile!=plan['profile']:raise ValueError('Exact literal profile/AST/quantity metadata changed')
    summary=read(ROOT/'runs/ampk_runtime_recovery_v1/summary.json')
    if summary.get('passed') is not True or summary['runtime_prefix']!=str(CACHE/'runtime'):
        raise ValueError('Accepted persistent inert runtime required')
    if plan['staged_roots']!=[row['recovered_path'] for row in summary['artifacts']]:
        raise ValueError('Explicit persistent runtime mapping changed')
    # Reuse this unchanged verifier with an explicitly NEW source map, rather
    # than authenticate or rewrite the old protocol's vanished private paths.
    verify_metadata_sources_and_shared_reuse({'input_sha256':{},
        'artifacts':read(ROOT/'models/ampk_cpu_runtime_stage_v1.json')['artifacts'],
        'source_pins':profile['source_pins']})
    for row in summary['artifacts']:
        prefix=Path(row['recovered_path']); inventory=prefix.parent/(row['name']+'.inventory.json')
        if prefix.parent!=CACHE/'runtime' or sha(inventory)!=row['inventory']['SHA256']:
            raise ValueError('Recovered inventory/mapping changed')
        entries=read(inventory)
        if {str(p.relative_to(prefix)) for p in prefix.rglob('*') if p.is_file()}!={x['path'] for x in entries}:
            raise ValueError('Unexpected candidate file/cache')
        for entry in entries:
            if sha(prefix/entry['path'])!=entry['SHA256']:raise ValueError('Candidate bytes changed')
        if sha(row['archive_path'])!=row['archive']['SHA256']:raise ValueError('Retained publisher archive changed')
    if plan['stdlib_root']!=sysconfig.get_path('stdlib'):raise ValueError('Standard library root changed')
    return info,profile


def prepare(output):
    _,profile=source_profile()
    helper=next(row for row in profile['source_pins'] if row['role']=='utility')
    _,helper_meta=helper_definition(Path(helper['path']).read_bytes(),helper['sha256'])
    packages=read(ROOT/'results/ampk_cpu_runtime_metadata_v2.json')['packages']|read(ROOT/'results/ampk_cpu_runtime_solver_overlay_v1.json')['overrides']
    summary=read(ROOT/'runs/ampk_runtime_recovery_v1/summary.json')
    plan={'schema':SCHEMA,'status':'DRAFT_ROOT_REVIEW_REQUIRED','action':'literal_source_coordinate_diagnostic',
        'input_sha256':{n:sha(ROOT/n) for n in INPUT_NAMES},'profile':profile,'helper_metadata':helper_meta,
        'staged_roots':[row['recovered_path'] for row in summary['artifacts']],
        'read_only_reuse':{n.replace('-','_'):packages[n] for n in ['numpy','scipy','typing-extensions']},
        'versions':{n:row['version'] for n,row in packages.items()},'stdlib_root':sysconfig.get_path('stdlib'),
        'conditions':CONDITIONS,'solver':SOLVER,'criteria':CRITERIA,
        'bounds':BOUNDS,'environment':ENVIRONMENT,'private_prefix':str(PRIVATE),
        'run_directory':'runs/ampk_reference_v1','physical_units_assigned':False,
        'calibrated_or_publication_profile_equivalence':False,'automatic_retries':0}
    authenticate(plan)
    # Compact JSON preserves insertion order; no source/state/parameter sorting.
    with Path(output).open('x') as stream:json.dump(plan,stream,separators=(',',':'));stream.write('\n')
    print(json.dumps({'draft':str(output),'sha256':sha(output),'bytes':Path(output).stat().st_size}))


def require_reference(plan,actual,expected):
    if (actual!=expected or plan.get('schema')!=SCHEMA or plan.get('status')!='FROZEN_ROOT_REVIEWED'
            or plan.get('action')!='literal_source_coordinate_diagnostic'
            or plan.get('bounds')!=BOUNDS or plan.get('environment')!=ENVIRONMENT
            or plan.get('conditions')!=CONDITIONS or plan.get('solver')!=SOLVER or plan.get('criteria')!=CRITERIA
            or plan.get('private_prefix')!=str(PRIVATE) or plan.get('run_directory')!='runs/ampk_reference_v1'
            or plan.get('automatic_retries')!=0 or plan.get('physical_units_assigned') is not False
            or plan.get('calibrated_or_publication_profile_equivalence') is not False):
        raise ValueError('Exact frozen source-coordinate reference scope required')


def run(protocol,expected,approvals):
    plan=read(protocol);require_reference(plan,sha(protocol),expected)
    if not sys.flags.no_site or not sys.dont_write_bytecode or resource.getrlimit(resource.RLIMIT_CORE)!=(0,0):
        raise ValueError('Fresh no-site/no-bytecode/core0 worker required')
    for name,digest in approvals.items():
        if sha(ROOT/name)!=digest:raise ValueError('Exact separate approval required')
    info,profile=authenticate(plan) # Includes full three shared distributions, not only metadata.
    from vhcell.ampk_reference_validation import validate_reference
    os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CPU,(120,120));os.umask(0o077)
    output=ROOT/plan['run_directory']
    if output.exists() or PRIVATE.exists():raise ValueError('Fresh once-only worker outputs required')
    output.mkdir(mode=0o700);PRIVATE.mkdir(mode=0o700)
    for name in ['cache','tmp','pycache']:(PRIVATE/name).mkdir(mode=0o700)
    sys.pycache_prefix=str(PRIVATE/'pycache')
    os.environ.update(plan['environment'])
    os.environ.update({'TMPDIR':str(PRIVATE/'tmp'),'XDG_CACHE_HOME':str(PRIVATE/'cache')})
    started=time.monotonic();result={'passed':False,'failure':None,'protocol_sha256':expected,
        'approval_sha256':approvals,'source_coordinate_only':True,'physical_units_assigned':False,
        'source_class_executed':False,'source_utility_calls':0,'artifacts':{},'private_prefix':str(PRIVATE)}
    try:
        names={'jax','jaxlib','equinox','diffrax','optimistix','lineax','jaxtyping',
            'ml_dtypes','opt_einsum','wadler_lindig','numpy','scipy','typing_extensions'}
        if names&set(sys.modules):raise ValueError('Candidate/shared dependency already imported before isolation')
        sys.path[:]=runtime_paths(plan['staged_roots'],plan['stdlib_root'])
        sys.meta_path.insert(0,ReadOnlyReuseFinder(plan['read_only_reuse']))
        modules={n:importlib.import_module(n) for n in sorted(names)}
        origins={n:module.__file__ for n,module in modules.items()}
        for name,origin in origins.items():
            if name in plan['read_only_reuse']:
                site=Path(plan['read_only_reuse'][name]['site_root']); package=site/name
                allowed=Path(origin).is_relative_to(package) if package.is_dir() else Path(origin)==site/(name+'.py')
            else:
                package=next(Path(p) for p in plan['staged_roots'] if Path(p).name.replace('-','_')==name)
                allowed=Path(origin).resolve().is_relative_to(package.resolve())
            if not allowed:raise ValueError('Module origin escaped selected distribution: '+name)
        versions={n:importlib.metadata.version(n) for n in plan['versions']}
        if versions!=plan['versions']:raise ValueError('Actual candidate versions changed')
        jax=modules['jax'];eqx=modules['equinox'];dfrx=modules['diffrax'];np=modules['numpy']
        jnp=importlib.import_module('jax.numpy')
        jax.config.update('jax_enable_x64',True);jax.config.update('jax_enable_compilation_cache',False)
        if jax.default_backend()!='cpu' or any(d.platform!='cpu' for d in jax.devices()):raise ValueError('CPU required')
        if jnp.asarray(1.).dtype!=jnp.float64:raise ValueError('Float64 required')
        result.update({'versions':versions,'module_origins':origins,'backend':jax.default_backend(),'dtype':'float64'})
        namespace={'eqx':eqx,'__name__':'__main__'}
        # Original class AST is untouched. The separate observer copies its full
        # pure assignment prefix, including derivative assignments, changing only return.
        exec(compile(ast.fix_missing_locations(ast.Module(body=[info['class_node'],info['flux_node']],type_ignores=[])),
                     profile['source_pins'][0]['path'],'exec'),namespace)
        model_class=namespace[info['class_node'].name];observe_flux=namespace['source_flux_observations']
        basal_model=model_class(**profile['metabolism']['metab_params_basal'])
        stress_model=model_class(**profile['metabolism']['metab_params_stress'])
        result['source_class_executed']=True
        helper=next(row for row in profile['source_pins'] if row['role']=='utility')
        node,metadata=helper_definition(Path(helper['path']).read_bytes(),helper['sha256'])
        if metadata!=plan['helper_metadata']:raise ValueError('Original helper AST changed')
        calls=SolverCallObserver(dfrx);utility_namespace={'dfrx':calls,'jnp':jnp,'__builtins__':{'int':int}}
        exec(compile(ast.Module(body=[node],type_ignores=[]),helper['path'],'exec'),utility_namespace)
        utility=utility_namespace['solve_traj_timeDepCaMKK']
        defaults=dict(zip(metadata['argument_order'][-len(utility.__defaults__):],utility.__defaults__))
        if (not isinstance(defaults['solver'],dfrx.Kvaerno5) or defaults['dt0']!=1e-10
                or defaults['n_chekpoints']!=1000 or defaults['pcoeff']!=0 or defaults['icoeff']!=1
                or defaults['dcoeff']!=0 or defaults['tmax_init']!=1000):raise ValueError('Source defaults changed')
        times=profile['diagnostic_stress_times'];parameters=list(profile['nominal_parameters'].values())
        initial=list(profile['initials'].values());adp=profile['state_order'].index('ADP');pcr=profile['state_order'].index('PCr')
        tcr=profile['metabolism']['metab_params_basal']['TCr'];records={}
        def evaluated(model,t,state):
            # Guard fractional ADP**2.568 BEFORE the unchanged source arithmetic.
            if (not all(math.isfinite(float(x)) for x in state) or min(state)<-1e-9
                    or state[adp]<0 or not -1e-9<=state[pcr]<=tcr+1e-9):raise ValueError('Saved source state outside declared real domain')
            signed,positive,negative=observe_flux(model,float(t),list(map(float,state)),parameters)
            rhs=model(float(t),list(map(float,state)),parameters)
            return {k:list(map(float,v)) for k,v in zip(['signed','positive','negative'],[signed,positive,negative])},list(map(float,rhs))
        for condition,tolerances in plan['conditions'].items():
            condition_started=time.monotonic();arrays={}
            try:
                calcium=jnp.asarray([.25],dtype=jnp.float64)
                result['source_utility_calls']+=1
                stress,basal=utility(dfrx.ODETerm(basal_model),dfrx.ODETerm(stress_model),initial.copy(),
                    calcium,profile['calcium_state_index'],parameters,jnp.asarray(times,dtype=jnp.float64),
                    rtol=tolerances['rtol'],atol=tolerances['atol'],pcoeff=.3,icoeff=.4)
                stress.block_until_ready();basal.block_until_ready()
                arrays={'basal':np.asarray(basal),'stress':np.asarray(stress),'times':np.asarray(times)}
                if (basal.shape!=(19,) or stress.shape!=(19,len(times)) or basal.dtype!=jnp.float64
                        or stress.dtype!=jnp.float64 or initial!=list(profile['initials'].values())):
                    raise ValueError('Source return shape/dtype/initial mutation')
                first=calls.records[-2];second=calls.records[-1]
                if (first!={'input_is_list':True,'input_shapes':[[]]*19,'output_is_list':True,'output_shapes':[[1]]*19}
                        or second!={'input_is_list':True,'input_shapes':[[1]]*19,'output_is_list':True,'output_shapes':[[len(times),1]]*19}
                        or calls.states[-1] is calls.outputs[-2]
                        or calls.states[-1][profile['calcium_state_index']] is not calcium
                        or any(calls.states[-1][i] is not calls.outputs[-2][i] for i in range(19) if i!=profile['calcium_state_index'])):
                    raise ValueError('Exact scalar-list/singleton shallow-copy contract failed')
                basal_flux,basal_rhs=evaluated(basal_model,1000.,arrays['basal'])
                trajectory=[evaluated(stress_model,t,arrays['stress'][:,i]) for i,t in enumerate(times)]
                stress_flux={k:np.asarray([row[0][k] for row in trajectory]).T for k in basal_flux}
                record={'basal':arrays['basal'].tolist(),'stress':arrays['stress'].tolist(),
                    'basal_rhs':basal_rhs,'stress_rhs':np.asarray([row[1] for row in trajectory]).T.tolist(),
                    'basal_flux':basal_flux,'stress_flux':{k:v.tolist() for k,v in stress_flux.items()}}
                arrays.update({'basal_rhs':np.asarray(basal_rhs),'stress_rhs':np.asarray(record['stress_rhs'])})
                for k in basal_flux:arrays['basal_'+k]=np.asarray(basal_flux[k]);arrays['stress_'+k]=stress_flux[k]
                records[condition]=record
            finally:
                # Preserve completed standard evidence if the tight solve later fails.
                if arrays:
                    buffer=io.BytesIO();np.savez_compressed(buffer,**arrays);raw=buffer.getvalue()
                    if len(raw)>128*1024:raise ValueError('Per-condition compressed raw cap128KiB')
                    path=output/(condition+'.npz')
                    with path.open('xb') as stream:stream.write(raw)
                    path.chmod(0o600)
                    result['artifacts'][condition]={'path':str(path.relative_to(ROOT)),
                        'sha256':sha(path),'bytes':len(raw),'arrays':list(arrays),
                        'condition_seconds':time.monotonic()-condition_started}
        validation_profile={k:profile[k] for k in ['state_order','flux_order','pools','initials',
            'calcium_state_index','calcium_reset_singleton','derivative_coefficients']}
        validation_profile.update({'TCr':tcr,'stress_times':times})
        assessment=validate_reference(validation_profile,records['standard'],records['tight'])
        result['validation']=assessment
        if assessment.get('passed') is not True:raise ValueError('Predeclared numerical/inventory criteria failed; raw diagnostics retained')
        if result['source_utility_calls']!=2 or len(calls.records)!=4:raise ValueError('Exactly2utilities/4phase integrations required')
        if any((PRIVATE/'pycache').rglob('*')):raise ValueError('Unexpected bytecode cache write')
        initial_rhs=list(map(float,basal_model(0.,initial,parameters)))
        if len(initial_rhs)!=19 or not all(math.isfinite(v) for v in initial_rhs):raise ValueError('Initial original RHS must be finite')
        result.update({'passed':True,'validation':assessment,'versions':versions,'module_origins':origins,
            'backend':jax.default_backend(),'dtype':str(basal.dtype),'phase_integrations':4,
            'solver_call_shapes':calls.records,'original_RHS_executed':True,'no_parameter_fits_or_clipping':True,
            'basal_observation':'Initial and terminal only; neither continuous-domain nor steady-state proof.',
            'initial_rhs':initial_rhs})
    except Exception as error:result['failure']={'type':type(error).__name__,'message':str(error)}
    try:
        authenticate(plan)
        if sha(protocol)!=expected:raise ValueError('Final protocol changed')
        for name,digest in approvals.items():
            if sha(ROOT/name)!=digest:raise ValueError('Final approval changed')
        result['all_pins_unchanged_after']=True
    except Exception as error:result.update({'passed':False,'exit_integrity_error':str(error)})
    result.update({'elapsed_seconds':time.monotonic()-started,'core_limits':list(resource.getrlimit(resource.RLIMIT_CORE)),
        'RSS_peak_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})
    body=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode()
    if len(body)>24576:raise ValueError('Compact reference summary cap24KiB')
    with (output/'summary.json').open('xb') as stream:stream.write(body)
    print(json.dumps({'passed':result['passed'],'failure':result['failure'],'summary_sha256':sha(output/'summary.json')}))
    return int(not result['passed'])


def audit_source(output):
    _,profile=source_profile()
    body=(json.dumps(profile,indent=2)+'\n').encode()
    with Path(output).open('xb') as stream:stream.write(body)
    print(json.dumps({'audit':str(output),'sha256':sha(output),'bytes':len(body),
        'states':19,'parameters':27,'constructor':18,'fluxes':29,'biological_calls':0}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--audit-source');parser.add_argument('--prepare')
    parser.add_argument('--run');parser.add_argument('--sha256');parser.add_argument('--root-review');parser.add_argument('--root-review-sha256')
    parser.add_argument('--peer-review');parser.add_argument('--peer-review-sha256')
    options=parser.parse_args()
    if options.audit_source:audit_source(options.audit_source)
    elif options.prepare:prepare(options.prepare)
    elif all([options.run,options.sha256,options.root_review,options.root_review_sha256,options.peer_review,options.peer_review_sha256]):
        raise SystemExit(run(options.run,options.sha256,{options.root_review:options.root_review_sha256,options.peer_review:options.peer_review_sha256}))
    else:parser.error('Choose source audit, preparation, or separately reviewed run')

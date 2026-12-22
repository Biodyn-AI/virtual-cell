#!/usr/bin/env python3
"""Prepare, or separately activate, a synthetic-only candidate CPU API check."""
import argparse
import ast
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import shutil
import sys
import sysconfig
import tempfile
import time

ROOT=Path('/home/ubuntu/virtual-human-cell')
DURABLE_PHASE_BYTES=256*1024
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from vhcell.ampk_cpu_contract import (
    helper_definition, require_contract, runtime_paths, ReadOnlyReuseFinder, synthetic_exact,
    SolverCallObserver,
)
from stage_ampk_cpu_runtime import authenticate as authenticate_stage

INPUT_NAMES=['scripts/run_ampk_cpu_contract.py','src/vhcell/ampk_cpu_contract.py',
    'src/vhcell/__init__.py','tests/test_ampk_cpu_contract.py',
    'scripts/launch_ampk_cpu_contract.py','tests/test_ampk_contract_outer.py',
    'scripts/run_ampk_cpu_contract.sh',
    'scripts/supervise_lm_payloads.py','scripts/stage_ampk_cpu_runtime.py',
    'scripts/stage_lm_payloads.py','scripts/run_python.py','requirements.lock.txt',
    'models/ampk_cpu_runtime_stage_v1.json','runs/ampk_cpu_runtime_stage_v1/summary.json',
    'results/ampk_cpu_stage_saved_independent_review_v1.json',
    'results/ampk_cpu_runtime_metadata_v2.json','results/ampk_cpu_runtime_solver_overlay_v1.json',
    'results/ampk_source_readiness_acquisition_v1.json',
    'results/ampk_rev1_static_source_audit_v1.json','results/resource_budget_phase_v4.json']


def sha(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block:=stream.read(65536):checksum.update(block)
    return checksum.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def authenticate(plan):
    if set(plan.get('input_sha256',{}))!=set(INPUT_NAMES):
        raise ValueError('Exact complete dependency pin set required')
    for relative,expected in plan['input_sha256'].items():
        if sha(ROOT/relative)!=expected:raise ValueError('Contract input changed: '+relative)
    stage=read(ROOT/'models/ampk_cpu_runtime_stage_v1.json')
    authenticate_stage(stage)
    summary=read(ROOT/'runs/ampk_cpu_runtime_stage_v1/summary.json')
    if (plan['staged_roots']!=[row['private_path'] for row in summary['artifacts']]
            or plan['stdlib_root']!=sysconfig.get_path('stdlib')):
        raise ValueError('Controlled runtime search roots changed')
    for package in summary['artifacts']:
        prefix=Path(package['private_path'])
        inventory=prefix.parent/(package['name']+'.inventory.json')
        if sha(inventory)!=package['inventory']['SHA256']:
            raise ValueError('Staged inventory changed')
        entries=read(inventory)
        actual={str(path.relative_to(prefix)) for path in prefix.rglob('*') if path.is_file()}
        if actual!={row['path'] for row in entries}:
            raise ValueError('Unexpected staged file or cache')
        for row in entries:
            if sha(prefix/row['path'])!=row['SHA256']:
                raise ValueError('Staged candidate bytes changed')
    for row in plan['source_pins']:
        if sha(row['path'])!=row['sha256']:raise ValueError('Source helper/caller changed')


def prepare(output):
    readiness=read(ROOT/'results/ampk_source_readiness_acquisition_v1.json')['rows']
    helper=readiness[0];caller=readiness[1]
    node,metadata=helper_definition(Path(helper['private']).read_bytes(),helper['sha256'])
    caller_bytes=Path(caller['private']).read_bytes()
    if hashlib.sha256(caller_bytes).hexdigest()!=caller['sha256']:raise ValueError('Exact caller required')
    calcium=[item for item in ast.walk(ast.parse(caller_bytes)) if isinstance(item,ast.Assign)
             and any(isinstance(target,ast.Name) and target.id=='ca_stress' for target in item.targets)]
    if len(calcium)!=1 or ast.unparse(calcium[0].value)!='jnp.array([args.ca_stress])':
        raise ValueError('Exact singleton calcium caller assignment required')
    static=read(ROOT/'results/ampk_rev1_static_source_audit_v1.json')['derivative_integer_coefficients']
    if static['Ca']!={'JCa':-1} or static['CaCaM']!={'JCa':1}:
        raise ValueError('Formal calcium source identity changed')
    base=read(ROOT/'results/ampk_cpu_runtime_metadata_v2.json')
    overlay=read(ROOT/'results/ampk_cpu_runtime_solver_overlay_v1.json')
    packages=base['packages']|overlay['overrides']
    summary=read(ROOT/'runs/ampk_cpu_runtime_stage_v1/summary.json')
    plan={'schema':'ampk_synthetic_cpu_contract_v1','status':'DRAFT_ROOT_REVIEW_REQUIRED',
        'action':'synthetic_cpu_api_only','human_model_calls':False,
        'input_sha256':{path:sha(ROOT/path) for path in INPUT_NAMES},
        'source_pins':[{'path':row['private'],'sha256':row['sha256']} for row in [helper,caller]],
        'helper_metadata':metadata,'caller_calcium':'jnp.array([args.ca_stress])',
        'formal_calcium_static_evidence':{'dCa':{'JCa':-1},'dCaCaM':{'JCa':1},
            'interpretation':'Formal segmentwise conserved sum only; caller reset creates a jump; not physical stoichiometry.'},
        'staged_roots':[row['private_path'] for row in summary['artifacts']],
        'read_only_reuse':{name.replace('-','_'):packages[name] for name in ['numpy','scipy','typing-extensions']},
        'versions':{name:row['version'] for name,row in packages.items()},
        'stdlib_root':sysconfig.get_path('stdlib'),
        'synthetic':{'initial_scalar_list':[1.,.2],'rates':[.7,.3,.9],
            'basal_diagnostic_horizon':.2,'stress_times':[0.,.05,.2],
            'calcium_index':1,'calcium_singleton':[.25],'rtol':1e-8,'atol':1e-11,
            'pcoeff':.3,'icoeff':.4,'analytic_abs_scale':1e-10,'analytic_rel_scale':1e-7},
        'bounds':{'CPU':1,'wall_seconds':120,'kill_after_seconds':5,'RSS_bytes':2*1024**3,
            'minimum_MemAvailable':6*1024**3,'minimum_root_tmpfs_free':1024**3,
            'private_bytes':16*1024**2,'durable_phase_bytes':DURABLE_PHASE_BYTES,'core_limits':[0,0]},
        'environment':{'JAX_PLATFORMS':'cpu','JAX_ENABLE_X64':'True',
            'JAX_ENABLE_COMPILATION_CACHE':'False','CUDA_VISIBLE_DEVICES':'',
            'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},
        'run_directory':'runs/ampk_cpu_contract_v1',
        'explicit_limits':'No biological RHS/class, parameter/target data, installation or new network; only the unchanged utility AST on analytic synthetic equations.'}
    os.sched_setaffinity(0,{0})
    authenticate(plan)
    with Path(output).open('x') as stream:json.dump(plan,stream,indent=2);stream.write('\n')
    print(json.dumps({'draft':str(output),'sha256':sha(output),'helper_ast_sha256':metadata['ast_sha256']}))


def run(protocol,expected,review,review_sha):
    plan=read(protocol);require_contract(plan,sha(protocol),expected)
    if sha(review)!=review_sha or resource.getrlimit(resource.RLIMIT_CORE)!=(0,0):
        raise ValueError('Exact separate review and inherited core0 required')
    if not sys.flags.no_site or not sys.dont_write_bytecode:
        raise ValueError('Fresh Python-S-B process required before activation')
    os.sched_setaffinity(0,{0})
    authenticate(plan)
    limits=plan['bounds']
    if limits!={'CPU':1,'wall_seconds':120,'kill_after_seconds':5,'RSS_bytes':2*1024**3,
        'minimum_MemAvailable':6*1024**3,'minimum_root_tmpfs_free':1024**3,
        'private_bytes':16*1024**2,'durable_phase_bytes':DURABLE_PHASE_BYTES,'core_limits':[0,0]}:
        raise ValueError('Unsupported synthetic contract bounds')
    if plan['environment']!={'JAX_PLATFORMS':'cpu','JAX_ENABLE_X64':'True',
        'JAX_ENABLE_COMPILATION_CACHE':'False','CUDA_VISIBLE_DEVICES':'',
        'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}:
        raise ValueError('Only the explicit CPU/private-cache environment is supported')
    os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CPU,(120,120))
    available=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    if available<6*1024**3 or min(shutil.disk_usage(ROOT).free,shutil.disk_usage('/run/user/1000').free)<1024**3:
        raise RuntimeError('Initial synthetic resource floors')
    output=ROOT/plan['run_directory'];output.mkdir(exist_ok=False,mode=0o700)
    private=Path(tempfile.mkdtemp(prefix='vhcell-ampk-contract-',dir='/run/user/1000'));private.chmod(0o700)
    for name in ['tmp','cache','pycache']:(private/name).mkdir(mode=0o700)
    # A fresh empty pycache prefix also prevents READS of unlisted shared .pyc.
    # -B alone only prevents writes; it does not suppress existing cache reads.
    sys.pycache_prefix=str(private/'pycache')
    os.environ.update(plan['environment'])
    os.environ.update({'TMPDIR':str(private/'tmp'),'XDG_CACHE_HOME':str(private/'cache')})
    print(json.dumps({'private_contract_prefix':str(private)}),flush=True)
    temporary=time.monotonic();result={'passed':False,'failure':None,
        'human_model_calls':0,'source_utility_calls':0,'private_prefix':str(private),
        'protocol_sha256':expected,'review_sha256':review_sha}
    try:
        staged_modules={'jax','jaxlib','equinox','diffrax','optimistix','lineax',
            'jaxtyping','ml_dtypes','opt_einsum','wadler_lindig','numpy','scipy','typing_extensions'}
        if staged_modules&set(sys.modules):raise ValueError('Candidate/reuse already imported before isolation')
        sys.path[:]=runtime_paths(plan['staged_roots'],plan['stdlib_root'])
        sys.meta_path.insert(0,ReadOnlyReuseFinder(plan['read_only_reuse']))
        modules={name:importlib.import_module(name) for name in sorted(staged_modules)}
        origins={name:module.__file__ for name,module in modules.items()}
        for name,origin in origins.items():
            if name in plan['read_only_reuse']:
                site=Path(plan['read_only_reuse'][name]['site_root'])
                package=site/name
                allowed=Path(origin).is_relative_to(package) if package.is_dir() else Path(origin)==site/(name+'.py')
            else:
                package=next(Path(root) for root in plan['staged_roots'] if Path(root).name.replace('-','_')==name)
                allowed=Path(origin).resolve().is_relative_to(package.resolve())
            if not allowed:raise ValueError('Imported module escaped selected distribution: '+name)
        versions={name:importlib.metadata.version(name) for name in plan['versions']}
        if versions!=plan['versions']:raise ValueError('Actual distribution version changed')
        jax=modules['jax'];dfrx=modules['diffrax'];jnp=importlib.import_module('jax.numpy')
        jax.config.update('jax_enable_x64',True)
        jax.config.update('jax_enable_compilation_cache',False)
        if jax.default_backend()!='cpu' or any(device.platform!='cpu' for device in jax.devices()):
            raise ValueError('CPU-only backend required')
        if jnp.asarray(1.).dtype!=jnp.float64:raise ValueError('Float64 contract failed')
        source=plan['source_pins'][0]
        node,metadata=helper_definition(Path(source['path']).read_bytes(),source['sha256'])
        if metadata!=plan['helper_metadata']:raise ValueError('Selected utility AST changed')
        observer=SolverCallObserver(dfrx)
        namespace={'dfrx':observer,'jnp':jnp,'__builtins__':{'int':int}}
        exec(compile(ast.Module(body=[node],type_ignores=[]),source['path'],'exec'),namespace)
        utility=namespace['solve_traj_timeDepCaMKK']
        defaults=dict(zip(metadata['argument_order'][-len(utility.__defaults__):],utility.__defaults__))
        if (not isinstance(defaults['solver'],dfrx.Kvaerno5) or defaults['dt0']!=1e-10
                or defaults['n_chekpoints']!=1000 or defaults['pcoeff']!=0
                or defaults['icoeff']!=1 or defaults['dcoeff']!=0 or defaults['tmax_init']!=1000):
            raise ValueError('Original solver/PID/checkpoint defaults changed')
        def vector_field(t,state,rates):
            a,b,c=rates
            return [-a*state[0],b*state[0]-c*state[1]]
        diagnostic=plan['synthetic'];initial=diagnostic['initial_scalar_list'].copy()
        rates=tuple(diagnostic['rates']);times=jnp.asarray(diagnostic['stress_times'],dtype=jnp.float64)
        calcium=jnp.asarray(diagnostic['calcium_singleton'],dtype=jnp.float64)
        term=dfrx.ODETerm(vector_field)
        result['source_utility_calls']=1
        stressed,basal=utility(term,term,initial,calcium,diagnostic['calcium_index'],rates,times,
            rtol=diagnostic['rtol'],atol=diagnostic['atol'],tmax_init=diagnostic['basal_diagnostic_horizon'],
            pcoeff=diagnostic['pcoeff'],icoeff=diagnostic['icoeff'])
        stressed.block_until_ready();basal.block_until_ready()
        if (len(observer.records)!=2 or observer.records[0]!={
                'input_is_list':True,'input_shapes':[[],[]],
                'output_is_list':True,'output_shapes':[[1],[1]]}
                or observer.records[1]!={'input_is_list':True,'input_shapes':[[1],[1]],
                    'output_is_list':True,'output_shapes':[[3,1],[3,1]]}
                or observer.states[1] is observer.outputs[0]
                or observer.states[1][0] is not observer.outputs[0][0]
                or observer.states[1][1] is not calcium):
            raise ValueError('Exact basal-list/singleton shallow-copy continuation failed')
        if (tuple(stressed.shape)!=(2,3) or tuple(basal.shape)!=(2,) or initial!=[1.,.2]
                or stressed.dtype!=jnp.float64 or basal.dtype!=jnp.float64):
            raise ValueError('Original returned squeeze/list continuation shapes changed')
        expected_basal=synthetic_exact(initial,rates,diagnostic['basal_diagnostic_horizon'])
        expected_stress=[synthetic_exact([expected_basal[0],.25],rates,t) for t in diagnostic['stress_times']]
        errors=[]
        pairs=list(zip(map(float,basal.tolist()),expected_basal))
        pairs.extend((float(stressed[i,j]),expected_stress[j][i]) for i in range(2) for j in range(3))
        for actual,wanted in pairs:
            if not math.isfinite(actual):raise ValueError('Nonfinite synthetic trajectory')
            errors.append(abs(actual-wanted)/(diagnostic['analytic_abs_scale']+diagnostic['analytic_rel_scale']*abs(wanted)))
        if max(errors)>1:raise ValueError('Frozen analytic error criterion failed')
        # Negative shape diagnostic only: do not run the helper with a scalar
        # calcium value, which is not the exact source caller's argument.
        wrong=[jnp.ones((1,)),jnp.asarray(.25)]
        if vector_field(0,wrong,rates)[1].shape==wrong[1].shape:
            raise ValueError('Synthetic scalar-replacement shape counterexample disappeared')
        if any((private/'pycache').rglob('*')):raise ValueError('Unexpected bytecode cache write')
        result.update({'passed':True,'versions':versions,'module_origins':origins,'backend':jax.default_backend(),
            'device_platforms':[device.platform for device in jax.devices()],
            'dtype':str(stressed.dtype),'basal_shape':list(basal.shape),'stress_shape':list(stressed.shape),
            'analytic_max_normalized_error':max(errors),'basal':basal.tolist(),'stress':stressed.tolist(),
            'solver_call_shape_records':observer.records,
            'shallow_copy_and_calcium_leaf_identity_passed':True,
            'singleton_calcium_preserved':True,'scalar_counterexample_only':True})
    except Exception as error:result['failure']={'type':type(error).__name__,'message':str(error)}
    try:
        authenticate(plan)
        if sha(protocol)!=expected or sha(review)!=review_sha:raise ValueError('Protocol/review changed')
        result['all_pins_unchanged_after']=True
    except Exception as error:
        result.update({'passed':False,'exit_integrity_error':str(error)})
    result.update({'elapsed_seconds':time.monotonic()-temporary,
        'RSS_peak_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'core_limits':list(resource.getrlimit(resource.RLIMIT_CORE))})
    allocated=sum(path.stat().st_blocks*512 for path in [private,*private.rglob('*')])
    result['private_allocated_bytes']=allocated
    if allocated>16*1024**2 or result['RSS_peak_bytes']>2*1024**3:
        result.update({'passed':False,'resource_error':'Final private/RSS peak exceeded registered limits'})
    body=(json.dumps(result,indent=2)+'\n').encode()
    if len(body)>8192:raise RuntimeError('Compact contract result cap')
    (output/'summary.json').write_bytes(body)
    print(json.dumps({'passed':result['passed'],'summary_sha256':sha(output/'summary.json')}))
    return int(not result['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare');parser.add_argument('--run')
    parser.add_argument('--sha256');parser.add_argument('--review');parser.add_argument('--review-sha256')
    options=parser.parse_args()
    if options.prepare:prepare(options.prepare)
    elif all([options.run,options.sha256,options.review,options.review_sha256]):
        raise SystemExit(run(options.run,options.sha256,options.review,options.review_sha256))
    else:parser.error('Use prepare or all separate reviewed run arguments')

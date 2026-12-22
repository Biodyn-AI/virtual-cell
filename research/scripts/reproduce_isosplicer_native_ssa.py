"""Separately gated one-copy source-hook trajectory; no native calls at import.

Reuse accepted source construction and the existing owned-process supervisor.
This new protocol never authorizes a repeat, parameter fit or source patch.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
HOOK='artifacts/isosplicer_source_v1/model/hook.py'
HOOK_SHA='0cad2a15dc0642e98f60cea5b68c14f469306adb09427478ecf420d244485eb4'
CONSTRUCTOR='scripts/reproduce_isosplicer_native_construction.py'
ACCEPTED='models/isosplicer_native_construction_protocol_v1.json'
CONSTRUCTION='results/isosplicer_native_construction_v1.json'
REVIEW='results/isosplicer_native_construction_saved_independent_review_v1.json'
COMPAT='models/isosplicer_lm_pylm_compat_protocol_v2.json'
CONTROLS={'gene':'SRSF6','mID':1,'coTrsc':True,'seed':20261117,'replicate':1,
    'horizon':232,'writeInterval':1.,'hookInterval':1.,'maxSteps':5000000,'cudaDevices':[]}
LIMITS={'CPU_count':1,'aggregate_CPU_seconds':60,'whole_external_wall_seconds':180,
    'worker_CPU_seconds':55,'per_process_AS_bytes':1024**3,'aggregate_owned_RSS_bytes':1024**3,
    'private_job_bytes':4*1024**2,'combined_candidate_bytes':384*1024**2,
    'compact_durable_bytes':128*1024,'compressed_raw_bytes':1024**2,
    'minimum_MemAvailable_bytes':6*1024**3,'minimum_root_tmpfs_free_bytes':1024**3}
INPUTS=[__file__,HOOK,CONSTRUCTOR,ACCEPTED,CONSTRUCTION,REVIEW,COMPAT,
    'models/isosplicer_native_hook_preparation_v2.json','src/vhcell/isosplicer_hook_observer.py',
    'tests/test_isosplicer_hook_observer.py','tests/test_isosplicer_native_ssa.py',
    'tests/test_isosplicer_native_ssa_wrapper.py','results/isosplicer_hook_core_independent_review_v1.json',
    'src/vhcell/isosplicer_raw_archive.py','tests/test_isosplicer_raw_archive.py',
    'scripts/run_isosplicer_native_ssa.sh','src/vhcell/isosplicer_dry.py','src/vhcell/isosplicer_native.py',
    'src/vhcell/__init__.py','artifacts/isosplicer_source_v1/model/isosplicer.py',
    'results/isosplicer_dry_v1.json','results/isosplicer_dry_saved_independent_review_v1.json',
    'results/isosplicer_lm_pylm_compat_v2.json','results/isosplicer_lm_pylm_compat_saved_independent_review_v2.json',
    'scripts/reproduce_lm_pylm_compat_v2.py','scripts/observe_lm_mappings_v2.py',
    'scripts/reproduce_lm_conformance.py','scripts/supervise_lm_payloads.py','results/resource_budget_phase_v4.json']
INPUTS+=['models/isosplicer_native_ssa_draft_v1.json','results/isosplicer_native_ssa_prelaunch_preservation_v1.json',
    'code_history/isosplicer_ssa_pre_guard_revision_v1_reproduce_isosplicer_native_ssa.py',
    'code_history/isosplicer_ssa_pre_guard_revision_v1_test_isosplicer_native_ssa.py']
INPUTS=[str(Path(name).relative_to(ROOT)) if Path(name).is_absolute() else name for name in INPUTS]


def sha(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for body in iter(lambda:handle.read(65536),b''):checksum.update(body)
    return checksum.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def load(name):
    spec=importlib.util.spec_from_file_location('ssa_'+Path(name).stem,ROOT/name)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def write(path,body,cap=1024**2):
    encoded=(json.dumps(body,indent=2,allow_nan=False)+'\n').encode()
    if len(encoded)>cap:raise ValueError('Bounded source-hook JSON required')
    with Path(path).open('xb') as handle:handle.write(encoded)


def validate_plan(plan):
    if (plan.get('schema')!='vhcell.isosplicer_native_ssa.v1'
            or plan.get('status')!='FROZEN_ROOT_REVIEWED'
            or plan.get('action')!='one_source_SRSF6_hook_trajectory'
            or plan.get('native_gene_or_SSA_authorized') is not True
            or plan.get('controls')!=CONTROLS or plan.get('limits')!=LIMITS
            or plan.get('PYTHONHASHSEED')!='0' or plan.get('hook_source_SHA256')!=HOOK_SHA):
        raise ValueError('New exact reviewed single-source-hook protocol required')


def accepted_construction():
    result=read(ROOT/CONSTRUCTION);review=read(ROOT/REVIEW)
    if (not result['passed'] or result['SSA_calls']!=0 or not review['passed']
            or review['summary_SHA256']!=sha(ROOT/CONSTRUCTION)
            or review['SSA_calls_in_original_and_review']!=0):
        raise ValueError('Accepted no-SSA native construction and saved independent review required')
    return result


def authenticate(plan):
    if not set(INPUTS)<=set(plan['input_sha256']):raise ValueError('Complete new source-hook closure required')
    for name,value in plan['input_sha256'].items():
        if sha(ROOT/name)!=value:raise ValueError('Source-hook input changed: '+name)
    accepted_construction()
    constructor=load(CONSTRUCTOR)
    for name,value in plan['borrowed_runtime_trees'].items():
        if constructor.tree_receipt(name)!=value:raise ValueError('Borrowed package tree changed: '+name)
    for name,value in plan['extra_runtime_files'].items():
        if sha(name)!=value:raise ValueError('Native reference/runtime input changed: '+name)
    compat=read(ROOT/COMPAT)
    for name,row in compat['actual_runtime_files'].items():
        if Path(name).stat().st_size!=row['bytes'] or sha(name)!=row['SHA256']:raise ValueError('Actual runtime changed: '+name)
    for name,value in compat['source_SHA256'].items():
        if sha(name)!=value:raise ValueError('Genuine CME source changed: '+name)
    if sha(ROOT/HOOK)!=HOOK_SHA:raise ValueError('Exact original hook required')


def prepare(output):
    accepted=accepted_construction();base=read(ROOT/ACCEPTED)
    private=Path(accepted['private_prefix']);operator=private/'native_operator.npz'
    if sha(operator)!=accepted['private_artifacts'][str(operator)]['sha256']:raise ValueError('Accepted graph changed')
    preparation=read(ROOT/'models/isosplicer_native_hook_preparation_v2.json')
    if preparation['source_enabled_first_threshold']!=1.:raise ValueError('Full enabled source-clock proof required')
    extra=dict(base['extra_runtime_files'])
    for path in [operator,private/'python_graph.json']:
        extra[str(path)]=sha(path)
    for name,value in preparation['input_SHA256'].items():
        if Path(name).name in ['GillespieDSolver.cpp','CMESolver.cpp']:
            if sha(name)!=value:raise ValueError('Active native clock/count source premise changed')
            extra[name]=value
    plan={'schema':'vhcell.isosplicer_native_ssa.v1','status':'DRAFT_ROOT_PEER_REVIEW_REQUIRED',
        'action':'one_source_SRSF6_hook_trajectory','native_gene_or_SSA_authorized':False,
        'controls':CONTROLS,'limits':LIMITS,'PYTHONHASHSEED':'0','hook_source_SHA256':HOOK_SHA,
        'source_class_AST_SHA256':preparation['source_class_AST_SHA256'],
        'input_sha256':{name:sha(ROOT/name) for name in INPUTS},
        'borrowed_runtime_trees':base['borrowed_runtime_trees'],'extra_runtime_files':extra,
        'XLSX_archives':base['XLSX_archives'],'packages':base['packages'],'workbook':base['workbook'],
        'python':base['python'],'reader_python':base['reader_python'],
        'accepted_operator':str(operator),'accepted_graph':str(private/'python_graph.json'),
        'expected_count_certificate':preparation['count_envelope_from_accepted_native_operator'],
        'free_factor_reset_targets':preparation['source_free_factor_reset_targets'],
        'supersedes_unexecuted_draft':'models/isosplicer_native_ssa_draft_v1.json',
        'prelaunch_revision':'Direct DRAFT worker calls reject before any imports; first stored count row equals source initial model and begin callback, alongside terminal link. Controls,source,clock,bounds and budgets unchanged.',
        'scope':'One source-default single-copy numerical trajectory, not a published-target or physiological validation; source factor resets stay open.'}
    validate_plan(dict(plan,status='FROZEN_ROOT_REVIEWED',native_gene_or_SSA_authorized=True))
    authenticate(plan);write(output,plan,96*1024)
    print(json.dumps({'draft':str(output),'SHA256':sha(output),'native_gene_or_SSA_calls':0}))


def count_certificate(np,plan,core):
    graph=read(plan['accepted_graph'])
    with np.load(plan['accepted_operator'],allow_pickle=False) as arrays:
        actual=core.count_envelope(graph['species'],arrays['initial'].tolist(),arrays['S'].tolist(),
            arrays['D'].tolist(),arrays['types'].tolist(),arrays['rates'][:,0].tolist(),
            plan['free_factor_reset_targets'],CONTROLS['horizon'],CONTROLS['maxSteps'])
    if actual!=plan['expected_count_certificate']:raise ValueError('Exact graph-proved count certificate changed')
    return graph,actual


def engine_worker(plan,private):
    validate_plan(plan)  # Direct internal calls must reject DRAFT before imports.
    import numpy as np
    import lm,h5py,pandas as pd,openpyxl,et_xmlfile
    from pyLM import CME
    from vhcell import isosplicer_hook_observer as core
    from vhcell.isosplicer_native import check_python_model
    constructor=load(CONSTRUCTOR);compat=read(ROOT/COMPAT)
    constructor.check_module_origins({'numpy':np,'pandas':pd,'h5py':h5py,'openpyxl':openpyxl,'et_xmlfile':et_xmlfile},plan,compat)
    versions={'numpy':np.__version__,'pandas':pd.__version__,'openpyxl':openpyxl.__version__,'et_xmlfile':et_xmlfile.__version__}
    if versions!=plan['packages'] or pd.options.mode.copy_on_write or h5py.__version__!='3.16.0':raise ValueError('Exact tested runtime required')
    if h5py.version.hdf5_version!='2.0.0':raise ValueError('Exact co-loaded h5py HDF5 required')
    if Path(lm.__file__).resolve()!=Path(compat['binding_proxy']).resolve():raise ValueError('Actual native binding changed')
    for name in ['pyLM','pyLM.CME','pyLM.LMLogger','pyLM.ipyInterface']:
        path=str(Path(sys.modules[name].__file__).resolve())
        if path not in compat['source_SHA256'] or sha(path)!=compat['source_SHA256'][path]:raise ValueError('Actual source CME changed')
    mapping=load('scripts/observe_lm_mappings_v2.py');provider=load('scripts/reproduce_lm_pylm_compat_v2.py')
    before=mapping.observe(CME.tqdm);provider.verify_hdf5_providers(before['ELF_files'],compat)
    graph,certificate=count_certificate(np,plan,core)
    model,genes,values,evidence=constructor.construct_source_model(CME,np,pd,plan['workbook'])
    check_python_model(model,read(ROOT/'results/isosplicer_dry_v1.json')['records'])
    if {str(k):float(v) for k,v in values['Values'].items()}!=graph['parameters_actual'] or model.parameters:
        raise ValueError('Source defaults/construction changed before simulation controls')
    model.setRandomSeed(CONTROLS['seed']);model.setWriteInterval(1.);model.setHookInterval(1.);model.setSimulationTime(232)
    model.parameters['maxSteps']=str(CONTROLS['maxSteps'])
    filename=private/'SRSF6.lm'
    if filename.exists():raise ValueError('Fresh source save required')
    model.save(str(filename))
    node=core.source_solver_definition((ROOT/HOOK).read_bytes(),HOOK_SHA)
    if hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()!=plan['source_class_AST_SHA256']:
        raise ValueError('Original source class AST changed')
    namespace={'lm':lm,'np':np}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(ROOT/HOOK),'exec'),namespace)
    observed=core.observed_solver_class(namespace['SplicingSolver'],np,model.species_id,
        certificate['upper_bounds'],plan['free_factor_reset_targets'],232)
    solver=observed(model.species_id,genes,gparams=values,coTrsc=True)
    report={'passed':False,'source_construction_evidence':evidence,'packages':versions,
        'count_certificate':certificate,'mapped_before':before,'observation':solver.observation}
    try:
        lm.runSolver(str(filename),1,solver,[],0)  # Exactly one fresh source solver.
        observation=solver.observation  # Owned Python copies only; never self.counts.
        if observation['begin_calls']!=1 or observation['end_calls']!=1 or observation['error'] is not None:
            raise ValueError('Native callback failure or swallowed source exception')
        report.update(native_file_SHA256=sha(filename),native_solver_calls=1)
        write(private/'native_completed.json',report)  # Preserve before later observers.
        after=mapping.observe(CME.tqdm);provider.verify_hdf5_providers(after['ELF_files'],compat)
        report.update(mapped_after=after,passed=True)
    except BaseException as error:
        report['error']={'type':type(error).__name__,'message':str(error)};raise
    finally:write(private/'engine.json',report,2*1024**2)


def reader_worker(plan,private):
    validate_plan(plan)
    if os.environ.get('LD_LIBRARY_PATH'):raise ValueError('Clean h5py-only reader required')
    import numpy as np
    import h5py
    from vhcell import isosplicer_hook_observer as core
    if any(name in sys.modules for name in ['lm','_pythonlm','pyLM']):raise ValueError('No engine in reader')
    compat=read(ROOT/COMPAT)
    if (np.__version__!='2.4.6' or h5py.__version__!='3.16.0' or h5py.version.hdf5_version!='2.0.0'
            or not Path(h5py.__file__).resolve().is_relative_to(Path(compat['reader_import_path']))):raise ValueError('Exact validated reader required')
    loaded=load('scripts/reproduce_lm_conformance.py').mapped_elfs()
    if any('libhdf5_serial' in Path(name).name for name in loaded):raise ValueError('Native HDF5 leaked into separate reader')
    graph,certificate=count_certificate(np,plan,core);engine=read(private/'engine.json')
    if not engine['passed'] or sha(private/'SRSF6.lm')!=engine['native_file_SHA256']:raise ValueError('Accepted unchanged native output required')
    with h5py.File(private/'SRSF6.lm','r') as file,np.load(plan['accepted_operator'],allow_pickle=False) as reference:
        for key,name in {'initial':'InitialSpeciesCounts','types':'ReactionTypes','rates':'ReactionRateConstants','S':'StoichiometricMatrix','D':'DependencyMatrix'}.items():
            actual=file['Model/Reaction/'+name][...];expected=reference[key]
            if actual.dtype!=expected.dtype or actual.shape!=expected.shape or actual.tobytes()!=expected.tobytes():raise ValueError('Native source operator changed: '+key)
        names=file['Parameters/SpeciesNames'];kind=h5py.check_string_dtype(names.dtype)
        if names.shape!=(75,1) or kind is None or kind.encoding!='utf-8' or names.asstr()[...].reshape(-1).tolist()!=graph['species']:raise ValueError('Source names/order changed')
        expected_params={'seed':'20261117','writeInterval':'1.0','hookInterval':'1.0','maxTime':'232','maxSteps':'5000000'}
        for key,value in expected_params.items():
            actual=file['Parameters'].attrs[key];actual=actual.decode() if isinstance(actual,bytes) else str(actual)
            if actual!=value:raise ValueError('Exact registered simulation parameter changed: '+key)
        if list(file['Simulations'])!=['0000001']:raise ValueError('Exactly one registered replicate required')
        group=file['Simulations/0000001'];counts=group['SpeciesCounts'][...];times=group['SpeciesCountTimes'][...]
        if (counts.dtype!=np.dtype('<i4') or counts.shape!=(233,75) or times.dtype!=np.dtype('<f8')
                or times.shape!=(233,) or np.any(counts<0) or np.any(counts>np.asarray(certificate['upper_bounds']))):raise ValueError('Bounded stored count/time layout required')
        completed=core.require_completed_horizon(times.tolist(),engine['observation'],certificate)
        initial=[graph['initial_counts'][name] for name in graph['species']]
        require_count_endpoints(counts[0].tolist(),counts[-1].tolist(),engine['observation'],initial)
        da,db=[graph['species'].index(name) for name in ['DA','DB']]
        if not np.all(counts[:,da]+counts[:,db]==2000):raise ValueError('Stored dummy conservation failed')
        gate=graph['species'].index('TrscAct_SRSF6_1')
        if np.any(counts[:,gate]>1) or np.any(np.diff(counts[:,gate])>0):raise ValueError('One-shot source gate regenerated')
        final_rna={name:int(counts[-1,i]) for i,name in enumerate(graph['species']) if name.startswith('m_')}
    write(private/'reader.json',{'passed':True,'completed':completed,'hook_count':len(engine['observation']['hooks']),
        'first_hook':engine['observation']['hooks'][0]['time'],'source_end_RNA_counts_unfitted':final_rna,
        'all_operator_arrays_unchanged':True,'source_names_exact':True,'loaded_ELF_files':loaded,'new_engine_calls':0})


def require_count_endpoints(stored_first,stored_last,observation,initial):
    if (stored_first!=initial or observation.get('begin_counts')!=initial
            or stored_last!=observation.get('end_counts')):
        raise ValueError('Stored initial/terminal and callback/native source count link failed')


def run(protocol,expected):
    started=time.monotonic();os.umask(0o077)
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    if sha(protocol)!=expected:raise ValueError('Exact protocol digest required')
    plan=read(protocol);validate_plan(plan);authenticate(plan)
    helper=load('scripts/reproduce_lm_conformance.py');watchdog=load('scripts/supervise_lm_payloads.py')
    result=ROOT/'results/isosplicer_native_ssa_v1.json';archive=ROOT/'artifacts/isosplicer_native_ssa_v1_raw.tar.gz'
    if result.exists() or archive.exists():raise ValueError('Fresh result/archive required; no retry')
    private=None;commands=[];failure=None;checked=None;raw=None;saved_archive=False
    compat=read(ROOT/COMPAT);accepted=accepted_construction()

    def guard():
        if sha(protocol)!=expected or time.monotonic()-started>175:raise RuntimeError('SSA integrity/work deadline')
        available=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        if available<LIMITS['minimum_MemAvailable_bytes'] or min(shutil.disk_usage(ROOT).free,shutil.disk_usage('/run/user/1000').free)<1024**3:
            raise RuntimeError('SSA RAM/filesystem floor')
        visible=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
        remaining_raw=0 if saved_archive else LIMITS['compressed_raw_bytes']
        if visible+3*1024**2+remaining_raw+LIMITS['compact_durable_bytes']>=1024**3:raise RuntimeError('SSA durable project/reserve guard')
        fixed=list(dict.fromkeys(compat['watched_private_prefixes']+
            [read(ROOT/'results/isosplicer_lm_pylm_compat_v2.json')['private_prefix'],accepted['private_prefix']]))
        own=helper.private_bytes(private) if private else 0
        if own>LIMITS['private_job_bytes'] or own+sum(helper.private_bytes(name) for name in fixed)>LIMITS['combined_candidate_bytes']:
            raise RuntimeError('SSA private/combined file cap')
        descendants=watchdog.owned_descendants();rss=0
        for child in descendants+[{'pid':os.getpid()}]:
            try:rss+=int((Path('/proc')/str(child['pid'])/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except FileNotFoundError:pass
        own_cpu=resource.getrusage(resource.RUSAGE_SELF);child_cpu=resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu=own_cpu.ru_utime+own_cpu.ru_stime+child_cpu.ru_utime+child_cpu.ru_stime+helper.process_cpu_seconds(item['pid'] for item in descendants)
        if rss>1024**3 or cpu>60:raise RuntimeError('SSA aggregate CPU/RSS cap')

    try:
        guard();private=Path(tempfile.mkdtemp(prefix='vhcell-isosplicer-ssa-',dir='/run/user/1000'));private.chmod(0o700)
        for name in ['modules','borrowed','tmp','cache','config']:(private/name).mkdir(mode=0o700)
        for name in [compat['binding_proxy'],compat['binding_extension']]:(private/'modules'/Path(name).name).symlink_to(name)
        for name in plan['borrowed_runtime_trees']:(private/'borrowed'/Path(name).name).symlink_to(name,target_is_directory=True)
        common={'PATH':str(Path(plan['python']).parent)+':/usr/bin:/bin','HOME':os.environ['HOME'],'LC_ALL':'C',
            'PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1','PYTHONHASHSEED':'0','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
            'TMPDIR':str(private/'tmp'),'XDG_CACHE_HOME':str(private/'cache'),'XDG_CONFIG_HOME':str(private/'config')}
        native=dict(common,LD_LIBRARY_PATH=compat['native_LD_LIBRARY_PATH'],PYTHONPATH=os.pathsep.join([
            str(private/'modules'),str(ROOT/'src'),compat['reader_import_path'],str(private/'borrowed'),
            compat['tqdm_root'],compat['source_parent']]+plan['XLSX_archives']))
        reader=dict(common,PYTHONPATH=compat['reader_import_path']+os.pathsep+str(ROOT/'src'))
        for mode,python,environment in [('engine',plan['python'],native),('reader',plan['reader_python'],reader)]:
            authenticate(plan);guard()
            argv=['/usr/bin/env','-i']+[key+'='+value for key,value in sorted(environment.items())]+[python]
            if mode=='engine':argv+=['-S']
            argv+=[str(Path(__file__).resolve()),'--mode',mode,'--protocol',str(protocol),'--protocol-sha',expected,'--private',str(private)]
            observed=watchdog.supervised(argv,private/(mode+'.log'),wall_seconds=175-(time.monotonic()-started),grace_seconds=3,probe=guard,log_cap=32768)
            commands.append({'mode':mode,'argv':argv,'result':observed})
            if not observed['passed']:raise RuntimeError('Source-hook worker failed: '+mode)
        checked=read(private/'reader.json')
        if not checked['passed']:raise ValueError('Native source horizon/readback failed')
        authenticate(plan);guard()
        if helper.private_bytes(private)+LIMITS['compressed_raw_bytes']>LIMITS['private_job_bytes']:
            raise ValueError('Reserve compressed archive inside the hard private-job cap')
        archive_raw_files=load('src/vhcell/isosplicer_raw_archive.py').archive_raw_files
        originals=[path for path in private.iterdir() if path.is_file() and not path.is_symlink()]
        raw=archive_raw_files(private,originals,private/'raw.tar.gz',LIMITS['compressed_raw_bytes'])
        guard()
        with (private/'raw.tar.gz').open('rb') as source,archive.open('xb') as target:shutil.copyfileobj(source,target)
        if sha(archive)!=raw['SHA256']:raise ValueError('Durable compressed archive differs from private original')
        saved_archive=True;guard();authenticate(plan)
    except BaseException as error:failure={'type':type(error).__name__,'message':str(error)}
    finally:
        try:
            authenticate(plan)
            if sha(protocol)!=expected:raise ValueError('Protocol changed at exit')
        except Exception as error:
            if failure is None:failure={'type':'IntegrityError','message':str(error)}
            else:failure['exit_integrity_error']=str(error)
        write(result,{'passed':failure is None,'failure':failure,'protocol_SHA256':expected,'private_prefix':str(private) if private else None,
            'commands':commands,'checks':checked,'raw_archive':dict(raw,path=str(archive)) if raw and saved_archive else None,
            'private_artifacts':helper.file_receipts(path for path in private.rglob('*') if path.is_file()) if private else {},
            'wall_seconds':time.monotonic()-started,'source_or_kinetic_parameters_modified':False,
            'scope':'One source-default single-gene trajectory; no experimental fit/isoform prediction validation or closed resource claim.'},65536)
    if failure:raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=['prepare','run','engine','reader'],default='prepare')
    parser.add_argument('--output',type=Path);parser.add_argument('--protocol',type=Path);parser.add_argument('--protocol-sha');parser.add_argument('--private',type=Path);args=parser.parse_args()
    if args.mode=='prepare':
        if args.output is None:raise ValueError('Nonexecuting draft output required')
        prepare(args.output)
    else:
        if args.protocol is None or not args.protocol_sha or sha(args.protocol)!=args.protocol_sha:raise ValueError('Frozen exact native-SSA protocol required')
        if args.mode=='run':run(args.protocol.resolve(),args.protocol_sha)
        else:
            resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(55,55));resource.setrlimit(resource.RLIMIT_AS,(1024**3,)*2)
            os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
            plan=read(args.protocol);validate_plan(plan);authenticate(plan)
            if os.environ.get('PYTHONHASHSEED')!='0' or sys.flags.hash_randomization!=0:raise ValueError('Hash seed zero before interpreter startup required')
            if args.private is None or not args.private.is_dir():raise ValueError('Existing controlled private prefix required')
            if args.mode=='engine':engine_worker(plan,args.private)
            else:reader_worker(plan,args.private)

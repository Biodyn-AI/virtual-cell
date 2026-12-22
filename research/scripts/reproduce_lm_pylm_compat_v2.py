"""Versioned unchanged pyLM/CME gate with explicit live-IPC observation.

Historical receipts are provenance. Their mutable old test-path closures are
not runtime dependencies: this gate authenticates actual current runtime bytes.
"""
import argparse
import ast
import hashlib
import importlib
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
SPECIES=['Clock','Gate','Product','Scratch']
ORDERS=['lm_then_h5py','h5py_then_lm']
SOURCE_PARENT=Path('/run/user/1000/vhcell-lm-source-36y1d8px/src/pylm')
SOURCE_SHA256={'__init__.py':'7f71b41540f0bcc395337d7c12f7978e66b22827fb357306969385354add48e4',
 'CME.py':'df2171b167e2e158e5ccf69999937af554f18145b65274b5fc249475e3936718',
 'LMLogger.py':'a0121e0baba25e066d8cf6d2a0080467a703c62cc9535d8c3aa435472b5f8258',
 'ipyInterface.py':'8ec319365f91ad490bcb1f8077d585e57d3bfec4720f5ed3705ab5e0a0cd13a2'}
PROJECT_INPUTS=['scripts/reproduce_lm_pylm_compat_v2.py','tests/test_lm_pylm_compat_v2.py',
 'scripts/run_lm_pylm_compat_v2.sh','scripts/observe_lm_mappings_v2.py','tests/test_lm_mapping_observer.py',
 'scripts/diagnose_tqdm_mapping_v1.py','scripts/diagnose_tqdm_mapping_v2.py',
 'results/tqdm_deleted_mapping_diagnostic_v2.json','results/tqdm_deleted_mapping_diagnostic_failure_v1.json',
 'results/isosplicer_lm_pylm_compat_v1.json','results/isosplicer_lm_pylm_compat_v1_exit.json',
 'results/isosplicer_lm_pylm_compat_partial_saved_review_v1.json',
 'results/isosplicer_lm_pylm_compat_preservation_v1.json','models/isosplicer_lm_pylm_compat_protocol_v1.json',
 'results/isosplicer_lm_direct_import_identity_v1.json',
 'results/isosplicer_lm_binding_validation_v1.json',
 'results/isosplicer_lm_binding_saved_independent_review_v1.json',
 'models/isosplicer_lm_binding_validation_protocol_v1.json',
 'models/isosplicer_lm_payload_stage_protocol_v1.json',
 'results/isosplicer_lm_conformance_readback_v1.json',
 'results/isosplicer_lm_conformance_readback_saved_independent_review_v1.json',
 'results/isosplicer_lm_source_stage_v1.json','results/isosplicer_lm_selected_source_manifest_v1.json',
 'results/isosplicer_lm_selected_source_manifest_amendment_v2.json',
 'results/isosplicer_lm_payload_stage_v1.json','results/isosplicer_lm_payload_saved_independent_review_v1.json',
 'scripts/supervise_lm_payloads.py','scripts/probe_lm_direct_import.py',
 'scripts/reproduce_lm_conformance.py','scripts/plan_lm_conformance.py',
 'scripts/read_lm_conformance_saved.py','results/resource_budget_phase_v4.json',
 'artifacts/tools/hdf5_reader_v1/installation_receipt.json',
 'artifacts/tools/hdf5_reader_v1/reader_validation.json']


def digest(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(65536),b''):checksum.update(chunk)
    return checksum.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def validate_names(names):
    if not names or any(not isinstance(name,str) or not name or not name.isascii() or not name.isprintable() for name in names) or len(set(names))!=len(names):
        raise ValueError('Unique nonempty printable ASCII names required before source lossy encoding')


def import_order(name):
    if name not in ORDERS:raise ValueError('Registered mixed import order required')
    return ['lm','h5py'] if name=='lm_then_h5py' else ['h5py','lm']


def check_import_trace(trace,order):
    names=import_order(order)
    expected=[{'module':names[0],'lm_loaded':names[0]=='lm','h5py_loaded':names[0]=='h5py'},
              {'module':names[1],'lm_loaded':True,'h5py_loaded':True}]
    if trace!=expected:raise ValueError('Observed fresh import order differs')


def module_imports(source):
    imports=[]
    for node in ast.parse(source).body:
        nodes=node.body if isinstance(node,ast.Try) else [node]
        for entry in nodes:
            if isinstance(entry,ast.Import):imports.extend(alias.name for alias in entry.names)
            elif isinstance(entry,ast.ImportFrom):imports.append('.'*entry.level+(entry.module or ''))
    return imports


def toy_model(CME):
    validate_names(SPECIES)
    simulation=CME.CMESimulation(volume=None,name='pyLM_compatibility_clock')
    simulation.defineSpecies(list(SPECIES))
    if simulation.species_id!=SPECIES or simulation.particleMap!={name:index+1 for index,name in enumerate(SPECIES)} or simulation.initial_counts!=dict.fromkeys(SPECIES,0):
        raise ValueError('Source species registration/order mismatch')
    simulation.addReaction('', 'Clock',10.)
    simulation.addReaction('Gate','Product',100.)
    simulation.setRandomSeed(20261117);simulation.setWriteInterval(.05)
    simulation.setHookInterval(.01);simulation.setSimulationTime(5.)
    simulation.parameters['maxSteps']='1000'
    return simulation


def require_frozen(plan,actual,expected):
    if (actual!=expected or plan.get('schema')!='vhcell.pylm_mixed_hdf5_preparation.v2'
            or plan.get('status')!='FROZEN_ROOT_REVIEWED' or plan.get('action')!='unchanged_pylm_mixed_hdf5_toy'
            or plan.get('native_import_or_file_IO_authorized') is not True or plan.get('orders')!=ORDERS
            or plan.get('species')!=SPECIES or plan.get('volume') is not None):
        raise ValueError('New reviewed frozen pyLM compatibility protocol required')


def load(relative):
    spec=importlib.util.spec_from_file_location('pylm_'+Path(relative).stem,ROOT/relative)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def check_engine_report(report,order):
    callback=report.get('callback',{})
    check_import_trace(report.get('actual_import_trace'),order)
    if (report.get('passed') is not True or report.get('order')!=order
        or report.get('h5py_version')!='3.16.0' or report.get('HDF5_version')!='2.0.0'
        or report.get('numpy_version')!='2.4.6' or report.get('pyLM_source_verified') is not True
        or report.get('volume') is not None or report.get('replicates')!=[1]
        or report.get('filename')!=report.get('file')
        or report.get('particle_map')!={name:i+1 for i,name in enumerate(SPECIES)}
        or report.get('HDF5_families')!=['h5py_bundled','native_serial']
        or callback.get('begin_calls')!=1 or callback.get('end_calls')!=1 or callback.get('error') is not None):
        raise ValueError('Actual source API/mixed context/callback conformance failed')


def verify_hdf5_providers(loaded,plan):
    """Family names alone cannot authenticate the co-loaded providers."""
    families=set()
    for name,row in loaded.items():
        if 'libhdf5' not in Path(name).name:continue
        expected=plan['actual_runtime_files'].get(name)
        if expected is None or row['bytes']!=expected['bytes'] or row['sha256']!=expected['SHA256']:
            raise ValueError('HDF5 provider is not an exact registered runtime file')
        if 'libhdf5_serial' in Path(name).name:families.add('native_serial')
        elif Path(name).is_relative_to(Path(plan['reader_import_path'])):families.add('h5py_bundled')
        else:raise ValueError('Unregistered HDF5 provider family')
    if families!={'h5py_bundled','native_serial'}:raise ValueError('Both exact HDF5 library families required')
    return sorted(families)


def checkpoint_native_completion(report,simulation,observer,filename,checkpoint):
    """Persist native facts before later observation can fail; overall stays false."""
    report.update(native_execution_completed=True,volume=simulation.volume,
        replicates=simulation.replicates,filename=simulation.filename,file=str(filename),
        particle_map=simulation.particleMap,callback=observer.report,
        native_file_bytes=filename.stat().st_size,native_file_SHA256=digest(filename))
    write_json(checkpoint,report)
    report['native_completion_checkpoint']={'path':str(checkpoint),'SHA256':digest(checkpoint)}


def authenticate(plan):
    for name,expected in plan['input_SHA256'].items():
        if digest(ROOT/name)!=expected:raise ValueError('Current gate input changed: '+name)
    for name,row in plan['actual_runtime_files'].items():
        if Path(name).stat().st_size!=row['bytes'] or digest(name)!=row['SHA256']:raise ValueError('Actual runtime byte identity changed: '+name)
    for name,expected in plan['source_SHA256'].items():
        if digest(name)!=expected:raise ValueError('Unchanged pyLM source identity changed: '+name)


def prepare(output):
    # No native/HDF5 imports, source execution, venv creation or file creation
    # other than the nonexecuting JSON draft occurs in this metadata stage.
    accepted=read(ROOT/'results/isosplicer_lm_conformance_readback_v1.json')
    review=read(ROOT/'results/isosplicer_lm_conformance_readback_saved_independent_review_v1.json')
    if not accepted['passed'] or accepted['original_full_run_passed'] is not False or not review['saved_readback_review_passed']:
        raise ValueError('Accepted distinct readback and independent saved review required')
    binding=read(ROOT/'models/isosplicer_lm_binding_validation_protocol_v1.json')
    identities=read(ROOT/'results/isosplicer_lm_direct_import_identity_v1.json')
    if not identities['passed'] or identities['h5py_imported'] or identities['pyLM_imported']:raise ValueError('Accepted direct binding identity required')
    runtime={}
    def add(path,size,checksum):
        record={'bytes':size,'SHA256':checksum}
        if str(path) in runtime and runtime[str(path)]!=record:raise ValueError('Conflicting runtime file identities')
        runtime[str(path)]=record
    for row in identities['loaded_files_after']:add(row['path'],row['bytes'],row['SHA256'])
    for row in binding['generated_files']:
        if Path(row['path']).name in ['lm.py','_pythonlm.so']:add(row['path'],row['bytes'],row['SHA256'])
    reader_root=ROOT/'artifacts/tools/hdf5_reader_v1'
    for row in read(reader_root/'reader_validation.json')['installed_files']:
        add(reader_root/row['path'],row['bytes'],row['sha256'])
    stage=read(ROOT/'results/isosplicer_lm_payload_stage_v1.json')
    tqdm_record=next(row for row in stage['artifacts'] if row['id']=='wheel_tqdm')
    inventory=Path(tqdm_record['source_private_inventory'])
    if digest(inventory)!=tqdm_record['inventory']['SHA256']:raise ValueError('Tqdm inventory differs')
    tqdm_root=Path(stage['private_prefix'])/'wheels/wheel_tqdm'
    for row in read(inventory):
        if row['kind']=='regular':add(tqdm_root/row['path'],row['bytes'],row['SHA256'])
    numpy=next(item for item in binding['borrowed'] if item['name']=='numpy') if 'borrowed' in binding else None
    if numpy is None:
        source_stage=read(ROOT/'models/isosplicer_lm_payload_stage_protocol_v1.json')
        numpy=next(item for item in source_stage['borrowed'] if item['name']=='numpy')
    for name in ['METADATA','RECORD']:
        path=Path(numpy['metadata_path'])/name;add(path,path.stat().st_size,numpy[name+'_SHA256'])
    for path in [Path(binding['python']).resolve(),(ROOT/'.venv/bin/python').resolve()]:add(path,path.stat().st_size,digest(path))
    diagnostic=read(ROOT/'results/tqdm_deleted_mapping_diagnostic_v2.json')
    for name,row in diagnostic['source_files'].items():add(name,row['bytes'],row['SHA256'])
    source={str(SOURCE_PARENT/'pyLM'/name):checksum for name,checksum in SOURCE_SHA256.items()}
    scans={name:module_imports(Path(name).read_text()) for name in source}
    reference=ROOT/'artifacts/lm_conformance_v1_saved/repeat_a.lm'
    if digest(reference)!='17905a5858ba5ef90e065a645f0453947d43c969a3d79b770fa199a8d3f81749':raise ValueError('Exact accepted direct-native reference required')
    add(reference,reference.stat().st_size,digest(reference))
    pins={name:digest(ROOT/name) for name in PROJECT_INPUTS}
    plan={'schema':'vhcell.pylm_mixed_hdf5_preparation.v2','status':'DRAFT_ROOT_PEER_REVIEW_REQUIRED',
        'action':'unchanged_pylm_mixed_hdf5_toy','native_import_or_file_IO_authorized':False,
        'candidate_commit':'bc58524c2d76c1b84313672b72b140f7f40b7819',
        'input_SHA256':pins,'actual_runtime_files':runtime,'source_SHA256':source,
        'source_module_imports':scans,'source_parent':str(SOURCE_PARENT),'orders':ORDERS,
        'species':SPECIES,'volume':None,'stochastic_rates':[10.,100.],
        'seed':20261117,'replicate':1,'max_time_s':5.,'max_steps':1000,
        'write_interval_s':.05,'hook_interval_s':.01,
        'python':binding['python'],'reader_python':str(ROOT/'.venv/bin/python'),
        'reader_import_path':str(reader_root/'site-packages'),'tqdm_root':str(tqdm_root),
        'numpy_read_only_allowed_paths':numpy['allowed_paths'],
        'native_LD_LIBRARY_PATH':binding['environment']['LD_LIBRARY_PATH'],
        'binding_proxy':next(path for path in runtime if path.endswith('/build/lm.py')),
        'binding_extension':next(path for path in runtime if path.endswith('/build/_pythonlm.so')),
        'direct_native_reference':str(reference),
        'historical_test_pin_maps_are_not_active_dependencies':True,
        'source_case_or_native_library_patches_allowed':False,
        'gene_SRSF6_or_cell_biology_model_authorized':False,
        'expected_source_SpeciesNames':{'shape':[4,1],'encoding':'utf-8','values':SPECIES,
            'lowercase_speciesNames_parameter_written':False},
        'planned_case_chain':'Each fresh import-order process loads real lm+h5py then genuine pyLM.CME; source CMESimulation(volume=None) builder/save/runSolver(cudaDevices=[]). Separate validated reader checks names, exact model and reference bitwise count/time arrays.',
        'metadata_preparation_v1_preserved':'models/isosplicer_lm_pylm_compat_preparation_v1.json',
        'supersedes_failed_attempt':'models/isosplicer_lm_pylm_compat_protocol_v1.json',
        'observation_revision':'Unknown/deleted ELF maps remain rejected. Only one exact live stdlib SemLock-handle-proven, non-executable shared /dev/shm semaphore page is separately recorded as unhashed IPC. Native completion evidence is checkpointed before post-model mapping observation.',
        'unresolved_execution_gate':'Root+peer review of concrete workers/controller/wrapper and new freeze required. This DRAFT authorizes no import/model IO.',
        'watched_private_prefixes':list(dict.fromkeys(binding['fixed_private_prefixes']+
            [read(ROOT/'results/isosplicer_lm_binding_validation_v1.json')['private_prefix'],
             str(Path(next(iter(accepted['preserved_native_artifacts']))).parent),accepted['private_prefix'],
             read(ROOT/'results/isosplicer_lm_pylm_compat_v1.json')['private_prefix'],
             diagnostic['private_prefix'],'/run/user/1000/vhcell-tqdm-maps-va4p6dgp'])),
        'proposed_bounds':{'CPU_count':1,'aggregate_process_CPU_seconds':30,'whole_external_wall_seconds':65,
            'per_process_AS_bytes':512*1024**2,'aggregate_owned_RSS_bytes':512*1024**2,
            'new_private_file_bytes':4*1024**2,'combined_candidate_file_bytes':384*1024**2,
            'minimum_MemAvailable_bytes':6*1024**3,'minimum_root_tmpfs_free_bytes':1024**3,
            'maximum_durable_job_bytes':128*1024}}
    authenticate(plan)
    body=json.dumps(plan,indent=2)+'\n'
    if len(body.encode())>96*1024:raise ValueError('Preparation metadata cap')
    with Path(output).open('x') as handle:handle.write(body)
    print(json.dumps({'draft':str(output),'SHA256':digest(output),'runtime_files':len(runtime),'native_imports_or_IO_calls':0}))


def write_json(path,body,cap=1024**2):
    encoded=(json.dumps(body,indent=2,allow_nan=False)+'\n').encode()
    if len(encoded)>cap:raise ValueError('Bounded compatibility JSON required')
    with Path(path).open('xb') as handle:handle.write(encoded)


def frozen_plan(protocol,expected):
    plan=read(protocol);require_frozen(plan,digest(protocol),expected);authenticate(plan);return plan


def worker_limits():
    os.umask(0o077);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(15,15))
    resource.setrlimit(resource.RLIMIT_AS,(512*1024**2,)*2)


def engine_worker(protocol,expected,private,order):
    plan=frozen_plan(protocol,expected);import_order(order);worker_limits();private=Path(private);os.chdir(private)
    report={'passed':False,'order':order};helpers=load('scripts/reproduce_lm_conformance.py')
    mapping=load('scripts/observe_lm_mappings_v2.py')
    try:
        if any(name in sys.modules for name in ['lm','_pythonlm','h5py','pyLM']):raise ValueError('Cold process import context required')
        trace=[]
        for name in import_order(order):
            importlib.import_module(name)
            trace.append({'module':name,'lm_loaded':'lm' in sys.modules,'h5py_loaded':'h5py' in sys.modules})
        check_import_trace(trace,order)
        report['actual_import_trace']=trace
        import lm,h5py,numpy as np
        CME=importlib.import_module('pyLM.CME')
        if (not Path(lm.__file__).resolve()==Path(plan['binding_proxy']).resolve()
                or not Path(h5py.__file__).resolve().is_relative_to(Path(plan['reader_import_path']))
                or h5py.__version__!='3.16.0' or h5py.version.hdf5_version!='2.0.0' or np.__version__!='2.4.6'):
            raise ValueError('Exact real binding/reader context required')
        for name in ['pyLM','pyLM.CME','pyLM.LMLogger','pyLM.ipyInterface']:
            module=sys.modules[name];source=Path(module.__file__).resolve()
            if str(source) not in plan['source_SHA256'] or digest(source)!=plan['source_SHA256'][str(source)]:raise ValueError('Actual pyLM source differs')
        if {name for name in sys.modules if name=='pyLM' or name.startswith('pyLM.')}!={'pyLM','pyLM.CME','pyLM.LMLogger','pyLM.ipyInterface'}:
            raise ValueError('Unregistered pyLM submodule imported')
        if getattr(CME.tqdm,'__module__',None)!='tqdm.std':raise ValueError('Actual staged tqdm required, not fallback')
        before=mapping.observe(CME.tqdm);loaded=before['ELF_files']
        families=verify_hdf5_providers(loaded,plan)
        report.update(pyLM_source_verified=True,h5py_version=h5py.__version__,
            HDF5_version=h5py.version.hdf5_version,numpy_version=np.__version__,
            HDF5_families=families,loaded_ELF_files_before_model=loaded,
            mapped_file_observation_before_model=before)
        simulation=toy_model(CME);filename=private/(order+'.lm')
        if filename.exists():raise ValueError('Fresh source-save output required')
        simulation.save(str(filename))  # Genuine unchanged writer; no replacement metadata.
        observer=helpers.callback_class(lm,np,helpers.case_spec('repeat_a'))()
        simulation.runSolver(str(filename),observer,replicates=1,cudaDevices=[],checkpointInterval=0)
        checkpoint_native_completion(report,simulation,observer,filename,private/(order+'.native_completed.json'))
        after=mapping.observe(CME.tqdm)
        verify_hdf5_providers(after['ELF_files'],plan)
        report.update(loaded_ELF_files_after_model=after['ELF_files'],mapped_file_observation_after_model=after)
        report['passed']=True
        check_engine_report(report,order);helpers.authenticate_files(loaded);authenticate(plan)
    except BaseException as error:
        report['passed']=False;report['error']={'type':type(error).__name__,'message':str(error)};raise
    finally:write_json(private/(order+'.json'),report)


def reader_worker(protocol,expected,private):
    plan=frozen_plan(protocol,expected);worker_limits();private=Path(private);os.chdir(private)
    if os.environ.get('LD_LIBRARY_PATH'):raise ValueError('No native LM loader path in separate reader')
    import h5py,numpy as np
    if any(name=='lm' or name=='_pythonlm' or name=='pyLM' or name.startswith('pyLM.') for name in sys.modules):raise ValueError('No LM import in separate reader')
    if h5py.__version__!='3.16.0' or h5py.version.hdf5_version!='2.0.0' or np.__version__!='2.4.6':raise ValueError('Validated reader versions required')
    if not Path(h5py.__file__).resolve().is_relative_to(Path(plan['reader_import_path'])):raise ValueError('Separate reader source path differs')
    reports={};reference=Path(plan['direct_native_reference'])
    with h5py.File(reference,'r') as baseline:
        for order in ORDERS:
            report=read(private/(order+'.json'));check_engine_report(report,order);filename=Path(report['file'])
            if digest(filename)!=report['native_file_SHA256']:raise ValueError('Source-produced file changed')
            with h5py.File(filename,'r') as file:
                for name in ['InitialSpeciesCounts','ReactionTypes','ReactionRateConstants','StoichiometricMatrix','DependencyMatrix']:
                    actual=file['Model/Reaction/'+name][...];expected_values=baseline['Model/Reaction/'+name][...]
                    if actual.dtype!=expected_values.dtype or actual.shape!=expected_values.shape or actual.tobytes()!=expected_values.tobytes():raise ValueError('Source model differs from registered direct-native operator: '+name)
                for name in ['numberSpecies','numberReactions']:
                    a=file['Model/Reaction'].attrs[name];b=baseline['Model/Reaction'].attrs[name]
                    if np.asarray(a).dtype!=np.dtype('<u4') or np.asarray(a).shape!=(1,) or np.asarray(a).tobytes()!=np.asarray(b).tobytes():raise ValueError('Source uint32 attribute differs')
                for name in ['SpeciesCounts','SpeciesCountTimes']:
                    a=file['Simulations/0000001/'+name][...];b=baseline['Simulations/0000001/'+name][...]
                    if a.dtype!=b.dtype or a.shape!=b.shape or a.tobytes()!=b.tobytes():raise ValueError('Actual source path changed seeded numeric trajectory: '+name)
                dataset=file['Parameters/SpeciesNames'];info=h5py.check_string_dtype(dataset.dtype)
                if 'speciesNames' in file['Parameters'] or 'speciesNames' in file['Parameters'].attrs:
                    raise ValueError('Unexpected lowercase speciesNames metadata')
                names=dataset.asstr()[...].reshape(-1).tolist()
                if dataset.shape!=(4,1) or info is None or info.encoding!='utf-8' or names!=SPECIES:raise ValueError('Actual source SpeciesNames metadata mismatch')
                for key in ['seed','maxSteps','maxTime','writeInterval','hookInterval']:
                    if file['Parameters'].attrs[key]!=baseline['Parameters'].attrs[key]:raise ValueError('Source parameter mismatch: '+key)
                counts=file['Simulations/0000001/SpeciesCounts'][...]
                if counts[-1].tolist()!=report['callback']['end_counts']:raise ValueError('Source live/stored endpoint mismatch')
                reports[order]={'passed':True,'source_SpeciesNames':names,'shape':[4,1],'encoding':info.encoding,
                    'reference_arrays_bitwise_equal':True,'end_counts':counts[-1].tolist()}
    authenticate(plan);write_json(private/'reader.json',{'passed':True,'cases':reports,'new_engine_or_SSA_calls':0})


def run(protocol,expected):
    started=time.monotonic();plan=frozen_plan(protocol,expected);helpers=load('scripts/reproduce_lm_conformance.py');watchdog=load('scripts/supervise_lm_payloads.py')
    result=ROOT/'results/isosplicer_lm_pylm_compat_v2.json'
    if result.exists():raise ValueError('Fresh compatibility result required')
    os.umask(0o077);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    private=None;commands=[];failure=None;checked=None
    def guard():
        if digest(protocol)!=expected:raise ValueError('Compatibility protocol changed')
        if time.monotonic()-started>60:raise TimeoutError('Whole compatibility work deadline')
        available=next(int(row.split()[1])*1024 for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))
        if available<6*1024**3 or min(shutil.disk_usage(ROOT).free,shutil.disk_usage('/run/user/1000').free)<1024**3:raise RuntimeError('RAM/filesystem floors')
        if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())+3*1024**2>=1024**3:raise RuntimeError('Durable project reserve')
        own=helpers.private_bytes(private) if private else 0
        if own>4*1024**2 or own+sum(helpers.private_bytes(p) for p in plan['watched_private_prefixes'])>384*1024**2:raise RuntimeError('Private candidate byte cap')
        rss=0
        for item in watchdog.owned_descendants()+[{'pid':os.getpid()}]:
            try:rss+=int((Path('/proc')/str(item['pid'])/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except FileNotFoundError:pass
        if rss>512*1024**2:raise RuntimeError('Aggregate owned RSS cap')
        usage=resource.getrusage(resource.RUSAGE_SELF);children=resource.getrusage(resource.RUSAGE_CHILDREN)
        if usage.ru_utime+usage.ru_stime+children.ru_utime+children.ru_stime+helpers.process_cpu_seconds(x['pid'] for x in watchdog.owned_descendants())>30:raise RuntimeError('Aggregate compatibility CPU cap')
    try:
        guard();private=Path(tempfile.mkdtemp(prefix='vhcell-lm-pylm-v2-',dir='/run/user/1000'));private.chmod(0o700)
        for name in ['modules','numpy','tmp','cache','config','matplotlib']:(private/name).mkdir(mode=0o700)
        for path in [plan['binding_proxy'],plan['binding_extension']]:(private/'modules'/Path(path).name).symlink_to(path)
        for path in plan['numpy_read_only_allowed_paths']:(private/'numpy'/Path(path).name).symlink_to(path,target_is_directory=True)
        native={'PATH':str(Path(plan['python']).parent)+':/usr/bin:/bin','HOME':os.environ['HOME'],'LC_ALL':'C',
            'PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
            'TMPDIR':str(private/'tmp'),'XDG_CACHE_HOME':str(private/'cache'),'XDG_CONFIG_HOME':str(private/'config'),'MPLCONFIGDIR':str(private/'matplotlib'),
            'PYTHONPATH':os.pathsep.join([str(private/'modules'),plan['reader_import_path'],str(private/'numpy'),plan['tqdm_root'],plan['source_parent']]),
            'LD_LIBRARY_PATH':plan['native_LD_LIBRARY_PATH']}
        reader={key:value for key,value in native.items() if key!='LD_LIBRARY_PATH'};reader['PYTHONPATH']=plan['reader_import_path']
        os.chdir(private)
        for mode,order,python,environment in [('engine',name,plan['python'],native) for name in ORDERS]+[('reader',None,plan['reader_python'],reader)]:
            authenticate(plan);guard();label=order or 'reader'
            argv=['/usr/bin/env','-i']+[key+'='+value for key,value in sorted(environment.items())]+[python,str(Path(__file__).resolve()),'--mode',mode,'--protocol',str(Path(protocol).resolve()),'--protocol-sha',expected,'--private',str(private)]
            if order:argv+=['--order',order]
            observed=watchdog.supervised(argv,private/(label+'.log'),wall_seconds=60-(time.monotonic()-started),grace_seconds=3,probe=guard,log_cap=32768)
            commands.append({'label':label,'argv':argv,'result':observed})
            if not observed['passed']:raise RuntimeError('Compatibility worker failed: '+label)
        checked=read(private/'reader.json')
        if not checked['passed']:raise ValueError('Separate read-only source-file assessment failed')
        authenticate(plan);guard()
    except BaseException as error:failure={'type':type(error).__name__,'message':str(error)}
    finally:
        try:
            authenticate(plan)
            if digest(protocol)!=expected:raise ValueError('Protocol changed at exit')
        except Exception as error:
            if failure is None:failure={'type':'IntegrityError','message':str(error)}
            else:failure['exit_integrity_error']=str(error)
        write_json(result,{'passed':failure is None,'failure':failure,'protocol_SHA256':expected,
            'private_prefix':str(private) if private else None,'commands':commands,'checks':checked,
            'private_artifacts':helpers.file_receipts(p for p in private.rglob('*') if p.is_file()) if private else {},
            'wall_seconds':time.monotonic()-started,'source_or_native_library_patches':False,
            'human_gene_or_cell_model_executed':False,'historical_backend_equivalence':False},65536)
    if failure:raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=['prepare','run','engine','reader'],default='prepare');parser.add_argument('--output',type=Path)
    parser.add_argument('--protocol',type=Path);parser.add_argument('--protocol-sha');parser.add_argument('--private',type=Path);parser.add_argument('--order');args=parser.parse_args()
    if args.mode=='prepare':
        if args.output is None:raise ValueError('Nonexecuting draft output required')
        prepare(args.output)
    else:
        if args.protocol is None or not args.protocol_sha:raise ValueError('Frozen protocol/hash required')
        if args.mode=='run':run(args.protocol.resolve(),args.protocol_sha)
        else:
            if args.private is None:raise ValueError('Owned private path required')
            if args.mode=='engine':engine_worker(args.protocol,args.protocol_sha,args.private,args.order)
            else:reader_worker(args.protocol,args.protocol_sha,args.private)

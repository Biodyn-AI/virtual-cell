"""Gated direct-LM synthetic conformance; no native import during preparation.

The engine worker imports lm/numpy only after a new frozen post-build manifest
authenticates actual binaries/libraries. The separate read-only HDF5 worker uses
the already validated h5py target; pyLM.CME and its SpeciesNames writer are not
used. These fixtures test candidate software contracts, not cell biology.
"""
import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = 'bc58524c2d76c1b84313672b72b140f7f40b7819'
BASE_SHA = '9408d2f7820aced83215991fad4258223d7262976e2b5cf943456e39a4e809cd'
SOURCE_SHA = '7c729413ff25083c66e63704df7f05b931a86c9e65e70c7deae36f31643d9db0'
SPECIES = ['Clock', 'Gate', 'Product', 'Scratch']
CASES = ['repeat_a','repeat_b','view','refresh0','refresh1','baseline','crossing',
         'horizon_before','horizon_equal','horizon_after']
REQUIRED_INPUTS = ['scripts/reproduce_lm_conformance.py','tests/test_lm_conformance_run.py',
    'scripts/plan_lm_conformance.py','models/isosplicer_lm_conformance_draft_v1.json',
    'results/isosplicer_lm_conformance_source_v1.json','scripts/supervise_lm_payloads.py',
    'scripts/probe_lm_direct_import.py',
    'artifacts/tools/hdf5_reader_v1/installation_receipt.json',
    'artifacts/tools/hdf5_reader_v1/reader_validation.json','/usr/bin/env']
LIMITS = {'CPU_count':1, 'CPU_seconds':30, 'wall_seconds':60,
          'RAM_bytes':512*1024**2, 'private_scratch_bytes':8*1024**2,
          'durable_receipt_bytes':128*1024, 'candidate_file_bytes':384*1024**2,
          'minimum_MemAvailable_bytes':6*1024**3, 'minimum_filesystem_free_bytes':1024**3}


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(65536),b''):digest.update(chunk)
    return digest.hexdigest()


def case_spec(name, tau=None):
    if name not in CASES:raise ValueError('Registered synthetic case required')
    spec={'name':name,'seed':20261117,'replicate':1,'max_steps':1000,
          'max_time_s':5.,'write_interval_s':.05,'hook_interval_s':.01,
          'initial_counts':[0,0,0,0],'species':list(SPECIES),
          'reaction_types':[0,1],'rates':[10.,100.],
          'stoichiometry':[[1,0],[0,-1],[0,1],[0,0]],
          'dependency':[[0,0],[0,1],[0,0],[0,0]],
          'hook_return':int(name=='refresh1')}
    if name in ['baseline','crossing'] or name.startswith('horizon_'):spec['max_steps']=1
    if name=='crossing' or name.startswith('horizon_'):
        horizons=tau_horizons(tau);spec['hook_interval_s']=tau/4
        if name.startswith('horizon_'):spec['max_time_s']=horizons[['horizon_before','horizon_equal','horizon_after'].index(name)]
    validate_case(spec)
    return spec


def validate_case(spec):
    guard_path=ROOT/'scripts/plan_lm_conformance.py'
    definition=importlib.util.spec_from_file_location('lm_input_guard',guard_path)
    guard=importlib.util.module_from_spec(definition);definition.loader.exec_module(guard)
    guard.validate_fixture(spec)
    if (spec.get('species')!=SPECIES or spec.get('initial_counts')!=[0]*4
            or spec.get('seed')!=20261117 or spec.get('replicate')!=1
            or spec.get('reaction_types')!=[0,1]
            or spec.get('stoichiometry')!=[[1,0],[0,-1],[0,1],[0,0]]
            or spec.get('dependency')!=[[0,0],[0,1],[0,0],[0,0]]
            or spec.get('rates')!=[10.,100.] or spec.get('max_steps')>1000
            or spec.get('max_time_s')>5. or spec.get('hook_return') not in [0,1]):
        raise ValueError('Exact bounded direct-engine toy required')


def tau_horizons(tau):
    if isinstance(tau,bool) or not isinstance(tau,(int,float)) or not math.isfinite(tau) or not 0<tau<5.:
        raise ValueError('A positive first-event time strictly inside the fixed horizon is required')
    before,after=math.nextafter(tau,-math.inf),math.nextafter(tau,math.inf)
    if before<=0:raise ValueError('First-event time has no positive preceding horizon')
    return [before,tau,after]


def validate_protocol(plan):
    if (plan.get('status')!='FROZEN_ROOT_REVIEWED' or plan.get('native_import_or_run_authorized') is not True
            or plan.get('action')!='direct_lm_conformance' or plan.get('candidate_commit')!=CANDIDATE
            or plan.get('base_draft_sha256')!=BASE_SHA or plan.get('source_receipt_sha256')!=SOURCE_SHA
            or plan.get('limits')!=LIMITS or plan.get('cases')!=CASES
            or plan.get('external_index_to_name')!=SPECIES
            or plan.get('SpeciesNames_policy')!='OMITTED_DIRECT_NATIVE_EXPLICIT_INDEX_MAP'
            or not plan.get('input_sha256') or not plan.get('runtime') or not plan.get('watched_private_prefixes')
            or not plan.get('resource_phase') or not plan.get('reader')):
        raise ValueError('New frozen post-build direct-native protocol and actual runtime pins required')
    if not set(REQUIRED_INPUTS)<=set(plan['input_sha256']):raise ValueError('Exact runner/source/reader dependency pins required')
    if (plan['input_sha256']['models/isosplicer_lm_conformance_draft_v1.json']!=BASE_SHA
            or plan['input_sha256']['results/isosplicer_lm_conformance_source_v1.json']!=SOURCE_SHA):
        raise ValueError('Exact source/base contract identities required')
    runtime=plan['runtime']
    for key in ['python','private_prefix','import_paths','environment','files_sha256','build_receipt','build_receipt_sha256',
                'binding_validation_receipt','binding_validation_receipt_sha256']:
        if not runtime.get(key):raise ValueError('Actual runtime '+key+' required; no placeholder backend')
    if not isinstance(runtime['files_sha256'],dict) or len(runtime['files_sha256'])<3:
        raise ValueError('Actual native binding and library files must be pinned')
    prefix=Path(runtime['private_prefix'])
    if not prefix.is_absolute() or runtime['python']!=str(prefix/'python/bin/python'):
        raise ValueError('Exact private runtime interpreter required')
    if runtime['environment'].get('PYTHONPATH')!=os.pathsep.join(runtime['import_paths']):
        raise ValueError('Explicit unchanged native import path contract required')
    if {str(prefix/'build/lm.py'),str(prefix/'build/_pythonlm.so')}-set(runtime['files_sha256']):
        raise ValueError('Actual generated proxy and Python3 binding must be pinned')
    reader=plan['reader']
    if (reader.get('python')!=str(ROOT/'.venv/bin/python')
            or reader.get('import_path')!=str(ROOT/'artifacts/tools/hdf5_reader_v1/site-packages')
            or not reader.get('files_sha256')):
        raise ValueError('Separately validated reader interpreter/installation required')


def callback_complete(report):
    return report.get('begin_calls')==1 and report.get('end_calls')==1 and report.get('error') is None


def callback_class(lm, np, spec):
    """Return a native subclass; never retain a borrowed view outside a callback."""
    class Observer(lm.GillespieDSolver):
        def __init__(self):
            super().__init__()
            self.report={'begin_calls':0,'end_calls':0,'hooks':[],'error':None}

        def copied_view(self):
            first,second=self.getSpeciesCountView(),self.getSpeciesCountView()
            valid=lambda value:(isinstance(value,np.ndarray) and value.shape==(4,)
                and value.dtype==np.dtype(np.uintc) and value.dtype.itemsize==ctypes.sizeof(ctypes.c_uint)
                and value.flags.writeable and not value.flags.owndata)
            if not valid(first) or not valid(second) or not np.shares_memory(first,second):
                raise ValueError('Borrowed writable unsigned native-count view contract failed')
            return first,second

        def onBeginTrajectory(self):
            self.report['begin_calls']+=1
            try:
                first,second=self.copied_view();self.report['begin_counts']=first.copy().tolist()
            except Exception as error:self.report['error']=str(error)
            return 0

        def hookSimulation(self, when):
            try:
                first,second=self.copied_view();before=first.copy().tolist()
                if not self.report['hooks']:
                    if spec['name']=='view':first[3]=17
                    if spec['name'] in ['refresh0','refresh1']:first[1]=1
                if first.tolist()!=second.tolist():raise ValueError('Fresh live view missed the source mutation')
                self.report['hooks'].append({'time':float(when),'before':before,'after':second.copy().tolist()})
                if len(self.report['hooks'])>spec['max_steps']:raise ValueError('Callback event bound exceeded')
            except Exception as error:self.report['error']=str(error)
            return spec['hook_return']

        def onEndTrajectory(self):
            self.report['end_calls']+=1
            try:
                first,second=self.copied_view();self.report['end_counts']=first.copy().tolist()
            except Exception as error:self.report['error']=str(error)
            return 0
    return Observer


def check_horizon_results(event_counts,hook_counts):
    if event_counts!=[0,0,1] or hook_counts!=[0,0,1]:raise ValueError('Source time>=horizon before-event contract failed')


def check_repeatability(first,second):
    encode=lambda values:b''.join(struct.pack('<d',float(value)) for value in values)
    if first['counts']!=second['counts'] or encode(first['times'])!=encode(second['times']):
        raise ValueError('Same-seed/replicate numeric counts/times are not bitwise reproducible')


def reaction_model(lm, spec):
    """Use the exact direct ReactionModel API/layout visible in pinned lm.i."""
    model=lm.ReactionModel();model.set_number_species(4);model.set_number_reactions(2)
    for value in spec['initial_counts']:model.add_initial_species_count(value)
    for index,kind in enumerate(spec['reaction_types']):
        model.add_reaction();reaction=model.mutable_reaction(index)
        reaction.set_type(kind);reaction.add_rate_constant(spec['rates'][index])
    for row in spec['stoichiometry']:
        for value in row:model.add_stoichiometric_matrix(value)
    for row in spec['dependency']:
        for value in row:model.add_dependency_matrix(value)
    return model


def parameters(spec):
    """Round-trip binary64 text, not a rounded physical-time conversion."""
    return {key:str(value) for key,value in {
        'seed':spec['seed'],'maxSteps':spec['max_steps'],'maxTime':spec['max_time_s'],
        'writeInterval':spec['write_interval_s'],'hookInterval':spec['hook_interval_s']}.items()}


def file_receipts(paths):
    return {str(Path(path).resolve()):{'bytes':Path(path).stat().st_size,'sha256':sha(path)}
            for path in sorted(set(map(str,paths)))}


def authenticate_files(files):
    for path,receipt in files.items():
        if not Path(path).is_file() or Path(path).stat().st_size!=receipt['bytes'] or sha(path)!=receipt['sha256']:
            raise ValueError('Runtime file identity changed: '+path)
        if 'inode' in receipt:
            metadata=Path(path).stat()
            if (metadata.st_ino,os.major(metadata.st_dev),os.minor(metadata.st_dev))!=(receipt['inode'],receipt['device_major'],receipt['device_minor']):
                raise ValueError('Observed runtime inode/device changed: '+path)


def reader_environment(reader, home):
    # This process must not see the direct engine's HDF5 1.10 loader prefix.
    return {'PATH':'/usr/bin:/bin','HOME':home,'LC_ALL':'C',
            'PYTHONPATH':reader['import_path'],'PYTHONNOUSERSITE':'1',
            'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}


def check_hdf5(spec,facts):
    expected={'species_count':4,'reaction_count':2,'SpeciesNames_present':False,
        'initial_counts':spec['initial_counts'],'reaction_types':spec['reaction_types'],
        'rates':spec['rates'],'rate_padding_all_nan':True,'rate_constants_shape':[2,10],
        'stoichiometry':spec['stoichiometry'],'dependency':spec['dependency'],
        'dtypes':{'initial':'<u4','types':'<u4','rates':'<f8','S':'<i4','D':'<u4','counts':'<i4','times':'<f8'},
        'parameters':parameters(spec)}
    for key,value in expected.items():
        if facts.get(key)!=value:raise ValueError('Native HDF5 schema/parameter mismatch: '+key)
    counts,times=facts.get('counts'),facts.get('times')
    if not isinstance(times,list) or not times or len(times)>1002 or len(counts)!=len(times):
        raise ValueError('Bounded aligned count/time records required')
    if any(not isinstance(row,list) or len(row)!=4 or any(type(n) is not int or not 0<=n<2**31 for n in row) for row in counts):
        raise ValueError('Finite nonnegative signed-int32 count records required')
    for row in counts:
        if row[0]>spec['max_steps'] or row[1]+row[2]>1 or row[3] not in ([0,17] if spec['name']=='view' else [0]):
            raise ValueError('Synthetic native count ownership/bounds failed')
        if spec['name'] not in ['refresh0','refresh1'] and row[1:3]!=[0,0]:
            raise ValueError('Inactive Gate/Product state changed outside refresh control')
    if counts[0]!=[0]*4 or times[0]!=0. or any(not math.isfinite(t) or t<0 or t>spec['max_time_s']+1e-9 for t in times):
        raise ValueError('Native initial state and bounded finite recording times required')
    if any(b<=a for a,b in zip(times,times[1:])):raise ValueError('Strictly increasing native recording times required')
    for before,after in zip(counts,counts[1:]):
        if any(after[j]<before[j] for j in [0,2,3]) or sum(after[1:3])<sum(before[1:3]):
            raise ValueError('Native birth/Scratch/owned-Gate pool monotonicity failed')
    # Step-limited runs append one actual event time. The source horizon
    # branch only fills the positive recording grid; it need not write t=max.
    grid=times[:-1] if spec['max_steps']==1 and counts[-1][0]==1 else times
    for when in grid:
        if abs(when-round(when/spec['write_interval_s'])*spec['write_interval_s'])>1e-9:
            raise ValueError('Source recording grid mismatch')
    # Reproduce only the source's recording schedule, never its SSA engine.
    # A step-limited event appends its actual tau; a horizon exit does not.
    step_limited=spec['max_steps']==1 and counts[-1][0]==1
    endpoint=times[-1] if step_limited else spec['max_time_s']
    expected=[0.];next_write=spec['write_interval_s']
    while next_write<=endpoint+1e-9:
        expected.append(next_write);next_write+=spec['write_interval_s']
        if len(expected)>1002:raise ValueError('Recording schedule exceeds registered bound')
    if step_limited:expected.append(endpoint)
    if len(times)!=len(expected) or any(abs(a-b)>1e-12 for a,b in zip(times,expected)):
        raise ValueError('Complete native recording schedule required')


def assess(engine,reader):
    """Check observed software contracts; no expectation is fitted to outputs."""
    if set(engine['cases'])!=set(CASES) or set(reader['cases'])!=set(CASES):
        raise ValueError('Exactly the registered ten native cases required')
    tau=engine['tau'];tau_horizons(tau)
    reports={}
    for name in CASES:
        observed=engine['cases'][name]
        expected=case_spec(name,tau if name=='crossing' or name.startswith('horizon_') else None)
        if observed['spec']!=expected or not callback_complete(observed['callback']):
            raise ValueError('Exact case specification and complete native callbacks required: '+name)
        reports[name]=observed['callback'];check_hdf5(expected,reader['cases'][name])
        if reports[name]['begin_counts']!=[0]*4:raise ValueError('Source onBegin initial counts changed')
        if reports[name]['end_counts']!=reader['cases'][name]['counts'][-1]:
            raise ValueError('Final live copy and native stored last recording disagree')
        if any(not 0<hook['time']<expected['max_time_s'] for hook in reports[name]['hooks']):
            raise ValueError('Post-event hooks must lie strictly inside the event horizon')
    check_repeatability(reader['cases']['repeat_a'],reader['cases']['repeat_b'])
    if reports['repeat_a']!=reports['repeat_b']:raise ValueError('Same-seed callback copies differ')
    view=reports['view']
    if (not view['hooks'] or view['hooks'][0]['after'][3]!=17 or view['end_counts'][3]!=17
            or reader['cases']['view']['counts'][-1][3]!=17):
        raise ValueError('Live Scratch write did not reach fresh view, final copy and HDF5')
    off,on=reports['refresh0'],reports['refresh1']
    if not off['hooks'] or not on['hooks'] or off['hooks'][0]!=on['hooks'][0]:
        raise ValueError('Refresh branches must share the identical safe first-hook mutation')
    if off['end_counts'][1:3]!=[1,0] or on['end_counts'][1:3]!=[0,1]:
        raise ValueError('Return0 cached inactivity and return1 propensity refresh outcomes required')
    for name in ['refresh0','refresh1']:
        if reader['cases'][name]['counts'][-1]!=reports[name]['end_counts']:
            raise ValueError('Refresh endpoint copy and stored final recording disagree')
    crossing=reports['crossing']
    if len(crossing['hooks'])!=1 or crossing['hooks'][0]['time']!=tau or crossing['end_counts'][0]!=1:
        raise ValueError('One post-event crossing hook exactly at baseline tau required')
    names=['horizon_before','horizon_equal','horizon_after']
    events=[reports[name]['end_counts'][0] for name in names]
    hooks=[len(reports[name]['hooks']) for name in names];check_horizon_results(events,hooks)
    return {'passed':True,'tau_s':tau,'horizon_event_counts':events,'horizon_hook_counts':hooks,
        'external_index_to_name':SPECIES,'native_SpeciesNames_written':False,
        'numeric_repeatability':True,'live_unsigned_view_and_scratch_write':True,
        'return_value_propensity_refresh':True,'one_post_event_crossing_hook':True,
        'all_ten_native_HDF5_schema_checks':True,'scope':'Direct engine synthetic conformance only; no splicing/cell biology or historical engine equivalence.'}


def load_json(path):return json.loads(Path(path).read_text())


def write_json(path,value,cap):
    encoded=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
    if len(encoded)>cap:raise ValueError('Bounded JSON output exceeded: '+str(path))
    with Path(path).open('xb') as stream:stream.write(encoded)


def authenticate_protocol(path,expected):
    if sha(path)!=expected:raise ValueError('Frozen conformance protocol changed')
    plan=load_json(path);validate_protocol(plan)
    for name,digest in plan['input_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered input changed: '+name)
    authenticate_files(plan['runtime']['files_sha256'])
    authenticate_files(plan['reader']['files_sha256'])
    runtime=plan['runtime']
    if (sha(ROOT/runtime['build_receipt'])!=runtime['build_receipt_sha256']
            or sha(ROOT/runtime['binding_validation_receipt'])!=runtime['binding_validation_receipt_sha256']):
        raise ValueError('Build/binding provenance changed')
    check_build_provenance(load_json(ROOT/runtime['build_receipt']),load_json(ROOT/runtime['binding_validation_receipt']))
    return plan


def check_build_provenance(original,accepted):
    if (original.get('passed') is not False or not original.get('failure')
            or accepted.get('passed') is not True
            or accepted.get('exit_input_authentication_and_original_build_tree_unchanged') is not True
            or accepted.get('rebuild_install_pyLM_h5py_or_SSA_executed') is not False):
        raise ValueError('Preserved failed build plus separately accepted immutable postbuild validation required')


def mapped_elfs():
    """Observe loaded regular ELF files; ambient hashes are acquisition receipts."""
    source=ROOT/'scripts/probe_lm_direct_import.py'
    definition=importlib.util.spec_from_file_location('mapped_file_identity',source)
    module=importlib.util.module_from_spec(definition);definition.loader.exec_module(module)
    files={}
    for row in module.loaded_files():
        path=Path(row['path'])
        with path.open('rb') as stream:magic=stream.read(4)
        if magic==b'\x7fELF':
            files[str(path.resolve())]={key:row[key] for key in ['bytes','inode','device_major','device_minor']}
            files[str(path.resolve())]['sha256']=row['SHA256']
    return files


def isolated_worker_limits(cpu_seconds):
    if type(cpu_seconds) is not int or not 1<=cpu_seconds<=LIMITS['CPU_seconds']:
        raise ValueError('Bounded remaining worker CPU required')
    os.umask(0o077);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_CPU,(cpu_seconds,cpu_seconds))
    resource.setrlimit(resource.RLIMIT_AS,(LIMITS['RAM_bytes'],LIMITS['RAM_bytes']))


def forbidden_imports(names):
    return sorted(name for name in sys.modules if any(name==prefix or name.startswith(prefix+'.') for prefix in names))


def engine_worker(protocol,expected,scratch,cpu_seconds):
    plan=authenticate_protocol(protocol,expected);isolated_worker_limits(cpu_seconds)
    scratch=Path(scratch);tau=None;observations={'cases':{},'passed':False}
    try:
        import lm
        import numpy as np
        import _pythonlm
        if forbidden_imports(['h5py','pyLM']):raise ValueError('Direct engine must remain h5py/pyLM-free')
        for module in [lm,_pythonlm]:
            if str(Path(module.__file__).resolve()) not in plan['runtime']['files_sha256']:
                raise ValueError('Actual binding module is outside the frozen manifest')
        loaded=mapped_elfs();observations['loaded_ELF_files_before_cases']=loaded
        hdf5={path for path in loaded if 'libhdf5' in Path(path).name}
        if not hdf5 or not hdf5<=set(plan['runtime']['files_sha256']):
            raise ValueError('Direct engine loaded an unregistered HDF5 library')
        for name in CASES:
            authenticate_protocol(protocol,expected)
            spec=case_spec(name,tau if name=='crossing' or name.startswith('horizon_') else None)
            filename=scratch/(name+'.lm')
            if filename.exists():raise ValueError('Fresh native HDF5 file required')
            lm.SimulationFile.create(str(filename));handle=lm.SimulationFile(str(filename))
            try:
                handle.setReactionModel(reaction_model(lm,spec))
                for key,value in parameters(spec).items():handle.setParameter(key,value)
            finally:handle.close()
            observer=callback_class(lm,np,spec)()
            # CPU-only candidate: no CUDA devices and no checkpoint thread.
            # runSolver catches native exceptions internally, so a return
            # alone never establishes success; both callback edges must run.
            lm.runSolver(str(filename),spec['replicate'],observer,[],0)
            observations['cases'][name]={'spec':spec,'callback':observer.report,
                'file':str(filename),'bytes':filename.stat().st_size,'sha256':sha(filename)}
            if not callback_complete(observer.report):raise ValueError('Missing callback edge or swallowed native failure: '+name)
            if name=='baseline':
                handle=lm.SimulationFile(str(filename))
                try:times=list(handle.getSpeciesCountTimes(spec['replicate']))
                finally:handle.close()
                if observer.report['end_counts'][0]!=1 or not times:raise ValueError('One-step synthetic baseline failed')
                tau=float(times[-1]);tau_horizons(tau);observations['tau']=tau
            if sum(p.stat().st_size for p in scratch.rglob('*') if p.is_file())>LIMITS['private_scratch_bytes']:
                raise ValueError('Native scratch byte cap')
        if forbidden_imports(['h5py','pyLM']):raise ValueError('Unexpected mixed HDF5/import path')
        authenticate_files(loaded);authenticate_protocol(protocol,expected)
        observations.update({'passed':True,'loaded_ELF_files_after_cases':mapped_elfs(),
            'ambient_ELF_digest_scope':'Fresh observed file identities, not publisher verification or prior host-byte pins.',
            'h5py_imported':False,'pyLM_imported':False,'numpy_version':np.__version__})
    except BaseException as error:
        observations['error']={'type':type(error).__name__,'message':str(error)}
        raise
    finally:write_json(scratch/'engine.json',observations,1024**2)


def reader_worker(protocol,expected,scratch,cpu_seconds):
    plan=authenticate_protocol(protocol,expected);isolated_worker_limits(cpu_seconds)
    if os.environ.get('LD_LIBRARY_PATH'):raise ValueError('Native loader path must not enter the HDF5 reader')
    import h5py
    import numpy as np
    if forbidden_imports(['lm','_pythonlm','pyLM']):raise ValueError('Reader must not load the native engine')
    if not Path(h5py.__file__).resolve().is_relative_to(Path(plan['reader']['import_path']).resolve()):
        raise ValueError('Reader import escaped the separately validated installation')
    if (h5py.__version__!='3.16.0' or h5py.version.hdf5_version!='2.0.0' or np.__version__!='2.4.6'):
        raise ValueError('Separately validated reader/library versions changed')
    result={'cases':{},'passed':False,'h5py_version':h5py.__version__,
            'HDF5_version':h5py.version.hdf5_version,'loaded_ELF_files':mapped_elfs()}
    engine=load_json(Path(scratch)/'engine.json')
    if engine.get('passed') is not True:raise ValueError('Accepted direct engine worker required before reading')
    datasets={'initial':'InitialSpeciesCounts','types':'ReactionTypes','rates':'ReactionRateConstants',
              'S':'StoichiometricMatrix','D':'DependencyMatrix'}
    for name in CASES:
        entry=engine['cases'][name];path=Path(scratch)/(name+'.lm')
        if sha(path)!=entry['sha256']:raise ValueError('Native HDF5 file changed before reader')
        with h5py.File(path,'r') as file:
            model=file['Model/Reaction'];group=file['Simulations/0000001']
            arrays={key:bounded_array(model[value]) for key,value in datasets.items()}
            arrays.update({'counts':bounded_array(group['SpeciesCounts']),'times':bounded_array(group['SpeciesCountTimes'])})
            attrs={key:(value.decode() if isinstance(value,bytes) else str(value)) for key,value in file['Parameters'].attrs.items()}
            facts={'species_count':int(model.attrs['numberSpecies']),'reaction_count':int(model.attrs['numberReactions']),
                'SpeciesNames_present':'SpeciesNames' in file['Parameters'] or 'SpeciesNames' in file['Parameters'].attrs,
                'initial_counts':arrays['initial'].tolist(),'reaction_types':arrays['types'].tolist(),
                'rates':arrays['rates'][:,0].tolist(),'rate_padding_all_nan':bool(np.isnan(arrays['rates'][:,1:]).all()),
                'rate_constants_shape':list(arrays['rates'].shape),'stoichiometry':arrays['S'].tolist(),
                'dependency':arrays['D'].tolist(),'dtypes':{key:value.dtype.str for key,value in arrays.items()},
                'parameters':{key:attrs[key] for key in parameters(entry['spec'])},
                'counts':arrays['counts'].tolist(),'times':arrays['times'].tolist()}
        check_hdf5(entry['spec'],facts);result['cases'][name]=facts
    authenticate_files(result['loaded_ELF_files']);authenticate_protocol(protocol,expected)
    result['passed']=True;write_json(Path(scratch)/'reader.json',result,1024**2)


def bounded_array(dataset):
    if dataset.size*dataset.dtype.itemsize>1024**2:raise ValueError('Bounded native HDF5 dataset required before read')
    return dataset[...]


def private_bytes(prefix):
    total=0
    for path in Path(prefix).rglob('*'):
        mode=path.lstat()
        if stat.S_ISREG(mode.st_mode) or stat.S_ISLNK(mode.st_mode):total+=mode.st_size
        elif not stat.S_ISDIR(mode.st_mode):raise ValueError('Unexpected private special file')
    return total


def process_cpu_seconds(pids,proc=Path('/proc'),clock_ticks=None):
    clock_ticks=os.sysconf('SC_CLK_TCK') if clock_ticks is None else clock_ticks
    total=0
    for pid in set(pids):
        try:fields=(Path(proc)/str(pid)/'stat').read_text().rpartition(') ')[2].split()
        except (FileNotFoundError,ProcessLookupError):continue
        total+=int(fields[11])+int(fields[12])
    return total/clock_ticks


def run(protocol,expected,output):
    """Run two sequential isolated workers only under a new reviewed freeze."""
    protocol=Path(protocol).resolve();plan=authenticate_protocol(protocol,expected);destination=Path(output).resolve()
    if not destination.is_relative_to(ROOT/'results'):raise ValueError('Dedicated project results path required')
    if destination.exists():raise ValueError('Fresh durable output required')
    spec=importlib.util.spec_from_file_location('owned_lm_watchdog',ROOT/'scripts/supervise_lm_payloads.py')
    watchdog=importlib.util.module_from_spec(spec);spec.loader.exec_module(watchdog)
    started=time.monotonic();cpu_start=resource.getrusage(resource.RUSAGE_CHILDREN)
    self_start=resource.getrusage(resource.RUSAGE_SELF)
    scratch=None;commands=[];failure=None;checked=None
    os.umask(0o077);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_CPU,(LIMITS['CPU_seconds'],LIMITS['CPU_seconds']))

    def cpu_used():
        children=resource.getrusage(resource.RUSAGE_CHILDREN);parent=resource.getrusage(resource.RUSAGE_SELF)
        completed=children.ru_utime+children.ru_stime-cpu_start.ru_utime-cpu_start.ru_stime
        own=parent.ru_utime+parent.ru_stime-self_start.ru_utime-self_start.ru_stime
        return own+completed+process_cpu_seconds(info['pid'] for info in watchdog.owned_descendants())

    def probe():
        authenticate_protocol(protocol,expected)
        if time.monotonic()-started>LIMITS['wall_seconds']:raise TimeoutError('Whole conformance work deadline')
        available=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        if available<LIMITS['minimum_MemAvailable_bytes']:raise RuntimeError('MemAvailable floor')
        if min(shutil.disk_usage(ROOT).free,shutil.disk_usage('/run/user/1000').free)<LIMITS['minimum_filesystem_free_bytes']:
            raise RuntimeError('Filesystem free floor')
        visible=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
        phase=load_json(ROOT/plan['resource_phase'])
        if visible+phase['reserved_future_output_bytes']>=1024**3:raise RuntimeError('Conservative project reserve floor')
        owned=private_bytes(scratch) if scratch else 0
        if owned>LIMITS['private_scratch_bytes'] or owned+sum(private_bytes(p) for p in plan['watched_private_prefixes'])>LIMITS['candidate_file_bytes']:
            raise RuntimeError('Private scratch/combined candidate byte cap')
        rss=0
        for process in watchdog.owned_descendants()+[{'pid':os.getpid()}]:
            try:rss+=int((Path('/proc')/str(process['pid'])/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (FileNotFoundError,ProcessLookupError):pass
        if rss>LIMITS['RAM_bytes']:raise RuntimeError('Aggregate owned RSS cap')
        if cpu_used()>LIMITS['CPU_seconds']:raise RuntimeError('Aggregate controller/worker CPU cap')

    try:
        probe();scratch=Path(tempfile.mkdtemp(prefix='vhcell-lm-conformance-',dir='/run/user/1000'));scratch.chmod(0o700)
        for name in ['tmp','cache','config','matplotlib']:(scratch/name).mkdir(mode=0o700)
        os.chdir(scratch)
        native=dict(plan['runtime']['environment'],HOME=os.environ['HOME'],TMPDIR=str(scratch/'tmp'),
            XDG_CACHE_HOME=str(scratch/'cache'),XDG_CONFIG_HOME=str(scratch/'config'),MPLCONFIGDIR=str(scratch/'matplotlib'))
        reader=reader_environment(plan['reader'],os.environ['HOME'])
        for mode,python,environment in [('engine',plan['runtime']['python'],native),('reader',plan['reader']['python'],reader)]:
            remaining=math.floor(LIMITS['CPU_seconds']-cpu_used())
            if remaining<1:raise RuntimeError('No remaining worker CPU budget')
            argv=['/usr/bin/env','-i']+[key+'='+value for key,value in sorted(environment.items())]+[
                python,str(Path(__file__).resolve()),mode,'--protocol',str(Path(protocol).resolve()),
                '--protocol-sha',expected,'--scratch',str(scratch),'--cpu-seconds',str(remaining)]
            observed=watchdog.supervised(argv,scratch/(mode+'.log'),wall_seconds=LIMITS['wall_seconds']-(time.monotonic()-started),
                grace_seconds=3,probe=probe,log_cap=32768)
            commands.append({'mode':mode,'argv':argv,'result':observed})
            if not observed['passed']:raise RuntimeError('Isolated worker failed: '+mode)
            probe()
        engine=load_json(scratch/'engine.json');readback=load_json(scratch/'reader.json')
        if not engine.get('passed') or not readback.get('passed'):raise ValueError('Two accepted workers required')
        checked=assess(engine,readback)
    except BaseException as error:
        failure={'type':type(error).__name__,'message':str(error)}
    finally:
        try:probe()
        except Exception as error:
            if failure is None:failure={'type':type(error).__name__,'message':str(error)}
            else:failure['exit_guard_error']=str(error)
        receipt={'passed':failure is None,'failure':failure,'protocol_sha256':expected,
            'private_prefix':str(scratch) if scratch else None,'checks':checked,'commands':commands,
            'wall_seconds':time.monotonic()-started,'aggregate_CPU_seconds':cpu_used(),
            'private_artifacts':file_receipts(p for p in scratch.rglob('*') if p.is_file()) if scratch else {},
            'historical_publication_backend_equivalence':False,'source_gene_or_cell_model_executed':False,
            'direct_engine_uses_external_species_index_map':True,'mixed_HDF5_in_one_process_tested':False}
        write_json(destination,receipt,LIMITS['durable_receipt_bytes'])
    if failure:raise SystemExit(1)


def prepare(output):
    """Seal actual saved runtime facts in a nonexecutable draft; no imports."""
    original='results/isosplicer_lm_cpu_build_v1.json'
    accepted='results/isosplicer_lm_binding_validation_v1.json'
    binding_plan_name='models/isosplicer_lm_binding_validation_protocol_v1.json'
    binding_review='results/isosplicer_lm_binding_saved_independent_review_v1.json'
    binding=load_json(ROOT/binding_plan_name);result=load_json(ROOT/accepted)
    check_build_provenance(load_json(ROOT/original),result)
    if (sha(ROOT/binding_plan_name)!=result['protocol_SHA256'] or load_json(ROOT/binding_review).get('passed') is not True):
        raise ValueError('Matching accepted postbuild protocol and independent saved review required')
    raw=result['direct_import_receipt'];worker=load_json(raw['path'])
    if sha(raw['path'])!=raw['SHA256'] or worker.get('passed') is not True or worker['h5py_imported'] or worker['pyLM_imported']:
        raise ValueError('Accepted h5py-free actual binding identity receipt required')
    runtime_files={row['path']:{'bytes':row['bytes'],'sha256':row['SHA256'],
        'inode':row['inode'],'device_major':row['device_major'],'device_minor':row['device_minor']}
        for row in worker['loaded_files_after']}
    for row in binding['generated_files']:
        runtime_files.setdefault(row['path'],{'bytes':row['bytes'],'sha256':row['SHA256']})
    runtime_files.update(file_receipts([raw['path']]))
    authenticate_files(runtime_files)
    reader_root=ROOT/'artifacts/tools/hdf5_reader_v1';reader_validation=load_json(reader_root/'reader_validation.json')
    reader_files={str(reader_root/row['path']):{'bytes':row['bytes'],'sha256':row['sha256']}
                  for row in reader_validation['installed_files']}
    reader_files.update(file_receipts([ROOT/'.venv/bin/python']));authenticate_files(reader_files)
    imports=[str(Path(result['private_prefix'])/'modules')]+binding['environment']['PYTHONPATH'].split(os.pathsep)
    environment=dict(binding['environment'],PYTHONPATH=os.pathsep.join(imports))
    inputs=dict(binding['input_SHA256'])
    dependencies=REQUIRED_INPUTS+[original,accepted,binding_plan_name,binding_review,
        'results/isosplicer_lm_binding_validation_v1_exit.json','runs/lm_binding_validation_v1.log',
        'results/resource_budget_phase_v4.json']
    for path in dependencies:inputs[path]=sha(ROOT/path)
    for path,expected in inputs.items():
        if sha(ROOT/path)!=expected:raise ValueError('Prior input changed: '+path)
    plan={'schema':'vhcell.direct_lm_conformance.v1','status':'DRAFT_ROOT_PEER_REVIEW_REQUIRED',
        'action':'direct_lm_conformance','native_import_or_run_authorized':False,
        'candidate_commit':CANDIDATE,'base_draft_sha256':BASE_SHA,'source_receipt_sha256':SOURCE_SHA,
        'cases':CASES,'limits':LIMITS,'external_index_to_name':SPECIES,
        'SpeciesNames_policy':'OMITTED_DIRECT_NATIVE_EXPLICIT_INDEX_MAP',
        'resource_phase':'results/resource_budget_phase_v4.json','input_sha256':inputs,
        'runtime':{'python':binding['python'],'private_prefix':binding['original_build_prefix'],
            'import_paths':imports,'environment':environment,'files_sha256':runtime_files,
            'build_receipt':original,'build_receipt_sha256':sha(ROOT/original),
            'binding_validation_receipt':accepted,'binding_validation_receipt_sha256':sha(ROOT/accepted)},
        'reader':{'python':str(ROOT/'.venv/bin/python'),'import_path':str(reader_root/'site-packages'),
            'files_sha256':reader_files,'h5py_version':'3.16.0','HDF5_version':'2.0.0','numpy_version':'2.4.6'},
        'watched_private_prefixes':binding['fixed_private_prefixes']+[result['private_prefix']],
        'toy_operator':case_spec('repeat_a'),
        'tau_policy':'One declared step-limited synthetic baseline supplies tau; same-seed crossing and binary64-neighbor horizons use it without rate/seed fitting.',
        'runtime_scope':'Original failed build remains failed. Separate accepted postbuild import supplies actual binding/library identities. Ambient/borrowed library hashes are observed receipts, not publisher or historical-runtime equivalence.',
        'isolation':'One direct lm/numpy process never imports h5py or pyLM. A fresh separate existing validated h5py reader uses no private LM LD_LIBRARY_PATH and only opens native HDF5 files read-only.',
        'original_build_passed':False,'postbuild_binding_validation_passed':True,
        'native_import_or_model_calls_during_preparation':0,
        'historical_publication_backend_equivalence':False,'biological_predictions_tested':False,
        'external_execution_requirement':'Parent-reviewed once-only external timeout65s/kill5s; inner owned-process watchdog60s. No job is authorized by this draft.'}
    validate_protocol(dict(plan,status='FROZEN_ROOT_REVIEWED',native_import_or_run_authorized=True))
    write_json(output,plan,96*1024)
    return {'draft':str(output),'sha256':sha(output),'runtime_files':len(runtime_files),'reader_files':len(reader_files),'native_calls':0}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','run','engine','reader'])
    parser.add_argument('--protocol');parser.add_argument('--protocol-sha')
    parser.add_argument('--output');parser.add_argument('--scratch');parser.add_argument('--cpu-seconds',type=int)
    args=parser.parse_args()
    if args.mode=='prepare':
        if not args.output:raise ValueError('Nonexecutable draft output required')
        print(json.dumps(prepare(args.output)));return
    if not args.protocol or not args.protocol_sha:raise ValueError('Frozen protocol and SHA256 required')
    if args.mode=='run':
        if not args.output:raise ValueError('New durable receipt path required')
        run(args.protocol,args.protocol_sha,args.output)
    else:
        if not args.scratch or args.cpu_seconds is None:raise ValueError('Explicit owned scratch and CPU budget required')
        worker=engine_worker if args.mode=='engine' else reader_worker
        worker(args.protocol,args.protocol_sha,args.scratch,args.cpu_seconds)


if __name__=='__main__':main()

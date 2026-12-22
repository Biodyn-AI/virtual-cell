"""Versioned read-only assessment of the preserved failed LM job.

The original engine, fixtures, criteria and files remain unchanged. Only the
native scalar/one-element uint32 attribute decoding is supplied here. There
is no engine worker or simulation entry point in this script.
"""
import argparse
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

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
FROZEN='models/isosplicer_lm_conformance_protocol_v1.json'
FROZEN_SHA='d0ddcfd0d00d80c164a1d455ef300f3c4bd93002e6a7376da1b9f0b9f7dd82c0'
FAILED='results/isosplicer_lm_conformance_v1.json'
FAILED_SHA='b20d8429e02d0020c260fc7a21a2e4b3a1fb0b4edf8fd01f764dc039e80453e7'
EXIT='results/isosplicer_lm_conformance_v1_exit.json'
EXIT_SHA='dd85a15c7eff15662d20ade89fb7ce846b4357d192b4a6303d4a5fea08963cf5'
HELPER_SHA='a6ff7ec2eaa035103d9f6de24d366657af836fadb6a2d3325596c2a9358a84af'
LIMITS={'CPU_count':1,'process_CPU_seconds':15,'external_wall_seconds':30,'external_kill_seconds':5,
        'process_AS_bytes':512*1024**2,'private_file_bytes':2*1024**2,
        'combined_candidate_file_bytes':384*1024**2,
        'durable_result_bytes':65536,'durable_job_bytes':131072,
        'minimum_MemAvailable_pre_post_bytes':6*1024**3,'minimum_filesystem_free_bytes':1024**3}


def digest(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for body in iter(lambda:stream.read(65536),b''):checksum.update(body)
    return checksum.hexdigest()


def helpers():
    path=ROOT/'scripts/reproduce_lm_conformance.py'
    if digest(path)!=HELPER_SHA:raise ValueError('Frozen helper changed before import')
    spec=importlib.util.spec_from_file_location('frozen_conformance_helpers',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def uint32_attribute(value,expected):
    """Accept genuine uint32 scalar/(1,) only; never truncate or infer type."""
    if not isinstance(value,(np.ndarray,np.uint32)):raise ValueError('Native uint32 HDF5 attribute required')
    array=np.asarray(value)
    if array.dtype!=np.dtype('<u4') or array.shape not in [(),(1,)]:
        raise ValueError('Unambiguous scalar or one-element uint32 attribute required')
    number=array.item()
    if type(number) is not int or number!=expected:raise ValueError('Exact native species/reaction count required')
    return number


def validate_plan(plan):
    if (plan.get('status')!='FROZEN_ROOT_REVIEWED' or plan.get('action')!='read_only_saved_native_conformance'
        or plan.get('native_engine_authorized') is not False or plan.get('limits')!=LIMITS
        or plan.get('source_protocol_sha256')!=FROZEN_SHA or plan.get('failed_result_sha256')!=FAILED_SHA
        or plan.get('failed_exit_sha256')!=EXIT_SHA or not plan.get('input_sha256')
        or not plan.get('retained_artifacts') or not plan.get('source_private_prefix')):
        raise ValueError('Separate frozen read-only retained-file protocol required')


def authenticate(plan):
    module=helpers();module.authenticate_protocol(ROOT/FROZEN,FROZEN_SHA)
    for path,expected in plan['input_sha256'].items():
        if digest(ROOT/path)!=expected:raise ValueError('Readback input changed: '+path)
    module.authenticate_files(plan['retained_artifacts'])
    original=module.load_json(ROOT/FAILED)
    if (original['passed'] is not False or original['failure']!={'type':'RuntimeError','message':'Isolated worker failed: reader'}
            or module.load_json(Path(plan['source_private_prefix'])/'engine.json')['passed'] is not True):
        raise ValueError('Exact preserved failed job with completed engine cases required')
    return module


def prepare(output):
    module=helpers();module.authenticate_protocol(ROOT/FROZEN,FROZEN_SHA)
    for path,expected in [(FROZEN,FROZEN_SHA),(FAILED,FAILED_SHA),(EXIT,EXIT_SHA)]:
        if digest(ROOT/path)!=expected:raise ValueError('Exact immutable failed attempt required')
    original=module.load_json(ROOT/FAILED);source=module.load_json(ROOT/FROZEN)
    inputs=dict(source['input_sha256'])
    for path in [FROZEN,FAILED,EXIT,'runs/lm_conformance_v1.log','scripts/read_lm_conformance_saved.py',
                 'tests/test_lm_conformance_readback.py','scripts/run_lm_conformance_readback.sh']:
        inputs[path]=digest(ROOT/path)
    plan={'schema':'vhcell.lm_saved_conformance_readback.v1','status':'DRAFT_ROOT_PEER_REVIEW_REQUIRED',
        'action':'read_only_saved_native_conformance','native_engine_authorized':False,
        'source_protocol_sha256':FROZEN_SHA,'failed_result_sha256':FAILED_SHA,'failed_exit_sha256':EXIT_SHA,
        'limits':LIMITS,'input_sha256':inputs,'source_private_prefix':original['private_prefix'],
        'retained_artifacts':original['private_artifacts'],
        'scope':'Decode uint32 scalar/(1,) attributes with .item(); reuse exact ten completed native cases and unchanged frozen schema/assessment. No source/case/criteria edit or new SSA.',
        'original_full_run_remains_failed':True,'reader_environment':module.reader_environment(source['reader'],os.environ['HOME']),
        'new_private_prefix_required':True,'read_only_hdf5_mode':'r','native_or_HDF5_calls_during_preparation':0}
    validate_plan(dict(plan,status='FROZEN_ROOT_REVIEWED'));authenticate(plan)
    module.write_json(output,plan,65536)
    return {'draft':str(output),'sha256':digest(output),'input_pins':len(inputs),'retained_files':len(plan['retained_artifacts']),'native_calls':0}


def read_native(file,spec,module):
    model=file['Model/Reaction'];group=file['Simulations/0000001']
    datasets={'initial':'InitialSpeciesCounts','types':'ReactionTypes','rates':'ReactionRateConstants','S':'StoichiometricMatrix','D':'DependencyMatrix'}
    arrays={key:module.bounded_array(model[value]) for key,value in datasets.items()}
    arrays.update({'counts':module.bounded_array(group['SpeciesCounts']),'times':module.bounded_array(group['SpeciesCountTimes'])})
    attrs={key:(value.decode() if isinstance(value,bytes) else str(value)) for key,value in file['Parameters'].attrs.items()}
    facts={'species_count':uint32_attribute(model.attrs['numberSpecies'],4),
        'reaction_count':uint32_attribute(model.attrs['numberReactions'],2),
        'SpeciesNames_present':'SpeciesNames' in file['Parameters'] or 'SpeciesNames' in file['Parameters'].attrs,
        'initial_counts':arrays['initial'].tolist(),'reaction_types':arrays['types'].tolist(),
        'rates':arrays['rates'][:,0].tolist(),'rate_padding_all_nan':bool(np.isnan(arrays['rates'][:,1:]).all()),
        'rate_constants_shape':list(arrays['rates'].shape),'stoichiometry':arrays['S'].tolist(),
        'dependency':arrays['D'].tolist(),'dtypes':{key:value.dtype.str for key,value in arrays.items()},
        'parameters':{key:attrs[key] for key in module.parameters(spec)},
        'counts':arrays['counts'].tolist(),'times':arrays['times'].tolist()}
    module.check_hdf5(spec,facts)
    return facts,{key:{'shape':list(np.asarray(model.attrs[key]).shape),'dtype':np.asarray(model.attrs[key]).dtype.str}
                  for key in ['numberSpecies','numberReactions']}


def run(protocol,expected,output):
    started=time.monotonic();protocol=Path(protocol).resolve();output=Path(output).resolve()
    if not output.is_relative_to(ROOT/'results'):raise ValueError('Dedicated project results path required')
    if digest(protocol)!=expected:raise ValueError('Readback protocol changed')
    plan=json.loads(protocol.read_text());validate_plan(plan);module=authenticate(plan)
    if output.exists():raise ValueError('Fresh readback result required')
    if os.environ.get('LD_LIBRARY_PATH'):raise ValueError('No private LM loader path in read-only reader')
    if os.environ.get('PYTHONPATH')!=str(ROOT/'artifacts/tools/hdf5_reader_v1/site-packages'):
        raise ValueError('Exact separately validated reader import path required')
    os.umask(0o077);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_CPU,(15,15));resource.setrlimit(resource.RLIMIT_AS,(LIMITS['process_AS_bytes'],)*2)
    private=None;failure=None;checked=None;readback={'cases':{},'attribute_evidence':{}}
    source_plan=module.load_json(ROOT/FROZEN)
    def guard():
        available=next(int(row.split()[1])*1024 for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))
        if available<LIMITS['minimum_MemAvailable_pre_post_bytes'] or min(shutil.disk_usage(ROOT).free,shutil.disk_usage('/run/user/1000').free)<1024**3:
            raise ValueError('Readback RAM/filesystem floor')
        phase=module.load_json(ROOT/'results/resource_budget_phase_v4.json')
        if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())+phase['reserved_future_output_bytes']>=1024**3:
            raise ValueError('Readback conservative project floor')
        fixed=source_plan['watched_private_prefixes']+[plan['source_private_prefix']]
        combined=sum(module.private_bytes(p) for p in fixed)+(module.private_bytes(private) if private else 0)
        if combined>LIMITS['combined_candidate_file_bytes']:raise ValueError('Combined candidate file cap')
    try:
        guard();private=Path(tempfile.mkdtemp(prefix='vhcell-lm-readback-',dir='/run/user/1000'));private.chmod(0o700);os.chdir(private)
        import h5py
        if (h5py.__version__!='3.16.0' or h5py.version.hdf5_version!='2.0.0' or np.__version__!='2.4.6'
                or module.forbidden_imports(['lm','_pythonlm','pyLM'])):raise ValueError('Exact separate read-only HDF5 context required')
        if not Path(h5py.__file__).resolve().is_relative_to(ROOT/'artifacts/tools/hdf5_reader_v1/site-packages'):
            raise ValueError('Reader import escaped validated prefix')
        readback['loaded_ELF_files']=module.mapped_elfs();engine=module.load_json(Path(plan['source_private_prefix'])/'engine.json')
        for name in module.CASES:
            path=Path(plan['source_private_prefix'])/(name+'.lm')
            with h5py.File(path,'r') as file:
                facts,attrs=read_native(file,engine['cases'][name]['spec'],module)
            readback['cases'][name]=facts;readback['attribute_evidence'][name]=attrs
        checked=module.assess(engine,readback)
        module.authenticate_files(readback['loaded_ELF_files']);authenticate(plan);guard()
    except BaseException as error:failure={'type':type(error).__name__,'message':str(error)}
    finally:
        try:
            authenticate(plan)
            if digest(protocol)!=expected:raise ValueError('Readback protocol changed at exit')
        except Exception as error:
            if failure is None:failure={'type':type(error).__name__,'message':str(error)}
            else:failure['exit_integrity_error']=str(error)
        if private:
            module.write_json(private/'readback.json',readback,1024**2)
            if module.private_bytes(private)>LIMITS['private_file_bytes']:raise ValueError('Readback private output cap')
        receipt={'passed':failure is None,'failure':failure,'protocol_sha256':expected,'original_full_run_passed':False,
            'checks':checked,'private_prefix':str(private) if private else None,
            'readback_artifact':module.file_receipts([private/'readback.json']) if private else {},
            'preserved_native_artifacts':plan['retained_artifacts'],'wall_seconds':time.monotonic()-started,
            'process_CPU_seconds':resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime,
            'new_SSA_or_engine_import_calls':0,'all_native_files_opened_read_only':True,
            'original_failed_output_rewritten':False,'criteria_or_case_changes':False}
        module.write_json(output,receipt,LIMITS['durable_result_bytes'])
    if failure:raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','run'])
    parser.add_argument('--output',required=True);parser.add_argument('--protocol');parser.add_argument('--protocol-sha');args=parser.parse_args()
    if args.mode=='prepare':print(json.dumps(prepare(args.output)))
    else:
        if not args.protocol or not args.protocol_sha:raise ValueError('Frozen read-only protocol/hash required')
        run(args.protocol,args.protocol_sha,args.output)

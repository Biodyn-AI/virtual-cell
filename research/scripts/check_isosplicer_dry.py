"""Gate one source-function construction into an in-memory recorder only."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import shutil
import sys
from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd
from vhcell.isosplicer_dry import CMERecorder,select_functions,canonical_reactions

ROOT=Path(__file__).resolve().parents[1]
SOURCE='artifacts/isosplicer_source_v1/model/isosplicer.py'
SOURCE_SHA='b23eb6bf91966e28e660db0955b1bfbea760a5a6c6ba919e7b4bcd33f25774d2'
TABLE='runs/isosplicer_gtf_stream_v5/gene_rows.json'
TABLE_SHA='d5c25cceff47bee926ed2340aba160f512623623dad2454607f45449efd4e8a5'
FACTS='results/isosplicer_gene_readiness_v1.json'
FACTS_SHA='5b8f792a34aea5a9b071df35158ea7d863b582b87903348ea4c08db462314030'
TOPOLOGY='runs/isosplicer_xlsx_v1/summary.json'
FUNCTIONS={'setSimVars','initSim','getGeneData','getIsoforms','getSpliceSiteIdx','getAllowedSplicePairs',
           'trscRxns','splicingRxnsUniform','index_to_letter'}
LIMITS={'CPU_affinity_count':1,'CPU_seconds':15,'external_wall_seconds':30,'external_kill_seconds':5,
        'process_AS_bytes':1024**3,'maximum_durable_job_bytes':131072,'maximum_result_bytes':98304,
        'minimum_filesystem_free_bytes':1024**3}
DEPENDENCIES=[SOURCE,TABLE,FACTS,TOPOLOGY,'results/isosplicer_xlsx_saved_independent_review_v1.json',
    'results/isosplicer_gene_readiness_independent_review_v1.json','src/vhcell/isosplicer_dry.py',
    'tests/test_isosplicer_dry.py','scripts/check_isosplicer_dry.py','scripts/run_isosplicer_dry.sh',
    'src/vhcell/__init__.py','scripts/run_python.py','requirements.lock.txt','pyproject.toml',
    'results/resource_budget_phase_v4.json']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def authenticate(pins):
    for name,expected in pins.items():
        path=ROOT/name
        if path.is_symlink() or sha(path)!=expected:raise ValueError('Pinned dry input changed: '+name)


def validate_plan(plan):
    if (plan.get('status')!='FROZEN_ROOT_REVIEWED' or plan.get('action')!='source_AST_dry_CME_recorder'
        or plan.get('dry_source_function_calls_authorized') is not True or plan.get('native_engine_authorized') is not False
        or plan.get('source_sha256')!=SOURCE_SHA or plan.get('table_sha256')!=TABLE_SHA or plan.get('facts_sha256')!=FACTS_SHA
        or plan.get('limits')!=LIMITS or plan.get('PYTHONHASHSEED')!='0' or not plan.get('input_sha256')):
        raise ValueError('Separate frozen source-only dry-construction protocol required')


def usage():
    phase=json.loads((ROOT/'results/resource_budget_phase_v4.json').read_text())
    total=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    free=shutil.disk_usage(ROOT).free
    if total+phase['reserved_future_output_bytes']+LIMITS['maximum_durable_job_bytes']>=1024**3 or free<=1024**3+LIMITS['maximum_durable_job_bytes']:
        raise ValueError('Dry project/free-space floor')
    return {'project_path_visible_bytes':total,'filesystem_free_bytes':free}


def prepare(output):
    authenticate({SOURCE:SOURCE_SHA,TABLE:TABLE_SHA,FACTS:FACTS_SHA});before=usage()
    pins={name:sha(ROOT/name) for name in DEPENDENCIES}
    plan={'schema':'vhcell.isosplicer_dry_construction.v1','status':'DRAFT_ROOT_PEER_REVIEW_REQUIRED',
        'action':'source_AST_dry_CME_recorder','dry_source_function_calls_authorized':False,'native_engine_authorized':False,
        'source_sha256':SOURCE_SHA,'table_sha256':TABLE_SHA,'facts_sha256':FACTS_SHA,'limits':LIMITS,
        'PYTHONHASHSEED':'0','input_sha256':pins,'selected_source_functions':sorted(FUNCTIONS),
        'expected_species':75,'expected_reactions':82,'expected_exact_duplicate_reactions':0,
        'packages':{'numpy':np.__version__,'pandas':pd.__version__},'resources_before':before,
        'scope':'One metadata-only exact source function route with accepted DataFrame copies and strict CME recorder. No lm/pyLM import, workbook/file writer, native model or SSA.',
        'rate_contract':'Raw source CME arguments, volume=None, no inferred scaling; exact duplicate triples accounted as in pinned CME.py. No kinetic parameter substitution.',
        'dataframe_contract':'Exact source setSimVars(None), integer coordinates/annotation rows unchanged, exactly two replaced read_excel calls; no actual workbook IO.',
        'no_source_function_calls_during_preparation':True}
    validate_plan(dict(plan,status='FROZEN_ROOT_REVIEWED',dry_source_function_calls_authorized=True));authenticate(pins)
    with Path(output).open('x') as stream:json.dump(plan,stream,indent=2,allow_nan=False);stream.write('\n')
    return {'draft':output,'sha256':sha(output),'input_pins':len(pins),'source_function_calls':0}


def run(protocol,expected,output):
    if sha(protocol)!=expected:raise ValueError('Frozen dry protocol changed')
    plan=json.loads(Path(protocol).read_text());validate_plan(plan)
    if not set(DEPENDENCIES)<=set(plan['input_sha256']):raise ValueError('Complete source dependency pins required')
    authenticate(plan['input_sha256']);before=usage()
    if os.environ.get('PYTHONHASHSEED')!='0' or sys.flags.hash_randomization!=0:
        raise ValueError('PYTHONHASHSEED=0 required before interpreter startup')
    if {'numpy':np.__version__,'pandas':pd.__version__}!=plan['packages'] or pd.options.mode.copy_on_write:
        raise ValueError('Registered pandas/NumPy and source chained-assignment context required')
    if any(name.split('.')[0] in {'lm','_pythonlm','pyLM','h5py','openpyxl'} for name in sys.modules):
        raise ValueError('No native engine or workbook module allowed in dry process')
    path=Path(output)
    if path.exists():raise ValueError('Fresh dry result required')
    os.umask(0o077);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_CPU,(15,15));resource.setrlimit(resource.RLIMIT_AS,(LIMITS['process_AS_bytes'],)*2)
    models=[];reads=[];failure=None;record={}
    try:
        rows=json.loads((ROOT/TABLE).read_text())['rows'];frame=pd.DataFrame(rows);snapshot=frame.copy(deep=True)
        def read_excel(name,*args,**kwargs):
            if name!='dry-table/SRSF6.xlsx' or args or kwargs:raise ValueError('Only source gene-table copy reads permitted')
            reads.append(name);return frame.copy(deep=True)
        def simulation(*args,**kwargs):
            model=CMERecorder(*args,**kwargs);models.append(model);return model
        namespace,provenance=select_functions((ROOT/SOURCE).read_bytes(),SOURCE_SHA,FUNCTIONS,
            {'np':np,'pd':SimpleNamespace(DataFrame=pd.DataFrame,read_excel=read_excel),
             'CME':SimpleNamespace(CMESimulation=simulation)})
        with warnings.catch_warnings(record=True) as observed,redirect_stdout(io.StringIO()) as printed:
            warnings.simplefilter('always')
            values=namespace['setSimVars'](varsFile=None);model=namespace['initSim'](values);genes={}
            namespace['getGeneData']('dry-table/','SRSF6',genes,mID=1)
            namespace['getIsoforms'](model,genes,'dry-table/','SRSF6',mID=1)
            namespace['trscRxns'](model,genes,values,coTrsc=True)
            namespace['splicingRxnsUniform'](model,genes,values)
        if len(models)!=1 or reads!=['dry-table/SRSF6.xlsx']*2 or len(model.species_id)!=75 or len(model.reactions)!=82 or model.exact_duplicate_calls:
            raise ValueError('Exact one-model/two-table-copy/75species/82reactions/source duplicate contract failed')
        pd.testing.assert_frame_equal(frame,snapshot)
        params={str(key):float(value) for key,value in values['Values'].items()}
        static=json.loads((ROOT/FACTS).read_text());base=static['source_default_arithmetic']['parameters']
        expected_params={**base,'V':static['nuclear_volume_L'],'AN':static['Avogadro_source'],'instantaneous':static['instantaneous_source_value']}
        if params!=expected_params:raise ValueError('Every actual source default or V/AN conversion must match static arithmetic')
        nonzero={'DA':1000,'DB':1000,**static['initial_free_factor_counts'],'g_SRSF6':1,'TrscAct_SRSF6_1':1}
        if {name:value for name,value in model.initial_counts.items() if value}!=nonzero:
            raise ValueError('Exact source initialization/factor counts required')
        gate='TrscAct_SRSF6_1';gate_columns=[];maximum_increment=0
        for index,reaction in enumerate(model.reactions):
            unpack=lambda value:[] if value=='' else [value] if isinstance(value,str) else list(value)
            delta=Counter(unpack(reaction['product']));delta.subtract(unpack(reaction['reactant']))
            maximum_increment=max(maximum_increment,max(delta.values(),default=0))
            if delta[gate]:gate_columns.append({'reaction_index0':index,'coefficient':delta[gate]})
        if gate_columns!=[{'reaction_index0':2,'coefficient':-1}] or maximum_increment!=1:
            raise ValueError('Source one-shot transcription gate/native increment premise failed')
        canonical=canonical_reactions(model.reactions)
        record={'source_provenance':provenance,'species_in_source_order':model.species_id,'one_based_particle_map':model.particleMap,
            'initial_counts':model.initial_counts,'source_reaction_calls':model.raw_reaction_calls,'effective_reactions':model.reactions,
            'canonical_reactions':canonical,'canonical_signature_sha256':hashlib.sha256(json.dumps(canonical,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            'parameters_actual':params,'volume':model.volume,'source_read_excel_replacements':reads,
            'source_copy_on_write':bool(pd.options.mode.copy_on_write),'warnings':[{'category':type(item.message).__name__,'text':str(item.message)[:1000]} for item in observed],
            'source_stdout_bytes':len(printed.getvalue().encode()),'source_stdout_sha256':hashlib.sha256(printed.getvalue().encode()).hexdigest(),
            'one_shot_gate_columns':gate_columns,'maximum_positive_native_per_state_increment':maximum_increment,
            'source_model_dimensions':{'species':75,'reactions':82,'duplicate_reaction_calls':0}}
        if any(name.split('.')[0] in {'lm','_pythonlm','pyLM','h5py','openpyxl'} for name in sys.modules):raise ValueError('Forbidden native/workbook import during dry source calls')
    except BaseException as error:failure={'type':type(error).__name__,'message':str(error)}
    finally:
        try:
            authenticate(plan['input_sha256'])
            if sha(protocol)!=expected:raise ValueError('Dry protocol changed at exit')
        except Exception as error:
            if failure is None:failure={'type':type(error).__name__,'message':str(error)}
            else:failure['exit_integrity_error']=str(error)
        result={'passed':failure is None,'failure':failure,'protocol_sha256':expected,'records':record,
            'PYTHONHASHSEED':os.environ.get('PYTHONHASHSEED'),'packages':plan['packages'],'resources_before':before,
            'native_model_constructed':False,'in_memory_recorder_constructed':bool(models),'LM_pyLM_HDF5_Excel_or_SSA_calls':0,
            'biological_predictions_validated':False,'source_or_parameters_modified':False}
        if failure and models:
            result['partial_recorder_evidence']=[{'species':model.species_id,'initial_counts':model.initial_counts,
                'raw_reactions':model.raw_reaction_calls} for model in models]
        encoded=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode()
        if len(encoded)>LIMITS['maximum_result_bytes']:raise ValueError('Dry result cap exceeded')
        with path.open('xb') as stream:stream.write(encoded)
    if failure:raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','run']);parser.add_argument('--output',required=True)
    parser.add_argument('--protocol');parser.add_argument('--protocol-sha');args=parser.parse_args()
    if args.mode=='prepare':print(json.dumps(prepare(args.output)))
    else:
        if not args.protocol or not args.protocol_sha:raise ValueError('Frozen dry protocol/hash required')
        run(args.protocol,args.protocol_sha,args.output)

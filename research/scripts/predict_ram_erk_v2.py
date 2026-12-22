"""Model-only Ram forecasts; no response reader, calibration or counter exists."""
import gc
import hashlib
import io
import json
import os
import sys
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE='data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
SOURCE_SHA='b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c'
PRIVATE='/home/ubuntu/.cache/vhcell-ram-benchmark-v2'
V1_SHA='404f4a9e0d32e7df3b9519403150df29b7b43be51a104782a97e5ce72eb8b536'
CAP=8*1024**2
LIGANDS=('E','H','HGF','P','F','I','INS')
DOSES=(0.,.01,.03164,.1,.3164,1.,3.164,10.,31.64)
INITIALIZATIONS=('source_zero','withdrawal4h')
TOLERANCES={'standard':{'rtol':1e-7,'atol':1e-12},'tight':{'rtol':1e-9,'atol':1e-14}}


def prediction_contract():
    return {'state_count':1196,'counter_count':0,'observer':'ppERKnuc','ligands':list(LIGANDS),
        'dose_ng_ml':list(DOSES),'nominal_EGF_nM_per_ng_ml':1/6.2,'initializations':list(INITIALIZATIONS),
        'times_seconds':list(range(0,3601,360)),'warmup_times_seconds':[0,14400],
        'tolerances':{k:dict(v) for k,v in TOLERANCES.items()},'jacobian_mode':'fixed','native_floor_nM':-1e-9,'observable_floor_nM':0.,
        'convergence_atol_nM':1e-6,'convergence_rtol':.005,'private_cap_bytes':CAP,
        'primary_clock_ordinal':31,'sensitivity_clock_ordinal':30,'baseline_ordinals':list(range(20,30)),
        'forecast_tolerance':'tight','raw_includes_time':True,'failure_JSON_reserve_bytes':262144,
        'source_initial_array':True,'exact_input_vector_hashes':True,
        'returned_t0_consistency':'per-run atol+rtol*maxabs; not an interpolation-error guarantee'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def vector_sha(values):return hashlib.sha256(np.asarray(values).tobytes(order='C')).hexdigest()


def dose_nM(ng_ml):
    if not np.isfinite(ng_ml) or ng_ml<0:raise ValueError('Finite nonnegative nominal dose required')
    return float(ng_ml)/6.2


def clock_indices(clock):
    if clock not in (30,31):raise ValueError('Only the two registered ordinal clocks exist')
    return list(range(clock,clock+11))


def reset_ligands(initial,species,ng_ml):
    initial=np.asarray(initial)
    if (initial.dtype!=np.float64 or initial.shape!=(len(species),) or len(set(species))!=len(species)
            or not set(LIGANDS)<=set(species) or not np.isfinite(initial).all()):raise ValueError('Complete finite native state/order required')
    state=initial.copy()
    for name in LIGANDS:state[species.index(name)]=dose_nM(ng_ml) if name=='E' else 0.
    return state


def assess_return(raw,times,species,initial,*,rtol,atol):
    raw=np.asarray(raw);times=np.asarray(times,dtype=np.float64)
    if raw.dtype!=np.float64 or raw.shape!=(len(times),len(species)+1) or not np.isfinite(raw).all():raise ValueError('Exact finite native return shape/dtype required')
    initial=np.asarray(initial)
    if initial.shape!=(len(species),) or not np.isfinite(initial).all():raise ValueError('Complete finite expected initial vector required')
    if not np.array_equal(raw[:,0],times):raise ValueError('Returned grid mismatch')
    if not np.isfinite([rtol,atol]).all() or rtol<=0 or atol<=0:raise ValueError('Declared positive run tolerances required')
    error=np.abs(raw[0,1:]-initial)/(atol+rtol*np.maximum(np.abs(raw[0,1:]),np.abs(initial)))
    if np.max(error)>1:raise ValueError('Returned initial state exceeds declared solver budget')
    values=raw[:,1:];observable=values[:,species.index('ppERKnuc')]
    native=bool(np.min(values)>=-1e-9);positive=bool(np.min(observable)>=0)
    return {'passed':native and positive,'initial_consistency_maximum_normalized_error':float(np.max(error)),'initial_consistency_worst_species':species[int(np.argmax(error))],'initial_consistency_maximum_absolute_difference_nM':float(np.max(np.abs(raw[0,1:]-initial))),'native_floor_passed':native,'observable_passed':positive,
        'minimum_native_nM':float(np.min(values)),'negative_native_count':int(np.count_nonzero(values<0)),
        'minimum_ppERKnuc_nM':float(np.min(observable)),'exact_nonnegative_native':bool(np.min(values)>=0)}


def compare_returns(standard,tight,species):
    a=np.asarray(standard);b=np.asarray(tight)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=len(species)+1 or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.array_equal(a[:,0],b[:,0]):raise ValueError('Same complete finite returned arrays required')
    x=a[:,1:];y=b[:,1:];error=np.abs(x-y)/(1e-6+.005*np.maximum(np.abs(x),np.abs(y)))
    where=np.unravel_index(np.argmax(error),error.shape)
    return {'passed':bool(np.max(error)<=1),'maximum_normalized_error':float(np.max(error)),
        'worst_time_index':int(where[0]),'worst_species':species[where[1]]}


def media_contrasts(curves):
    curves=np.asarray(curves)
    if curves.shape!=(9,11) or not np.isfinite(curves).all():raise ValueError('Nine complete source curves required')
    return curves[1:]-curves[0]


def safe_json(value):
    if isinstance(value,dict):return {k:safe_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [safe_json(v) for v in value]
    if isinstance(value,(float,np.floating)) and not np.isfinite(value):return str(float(value))
    if isinstance(value,np.generic):return value.item()
    return value


def private_usage(prefix):
    paths=[prefix,*prefix.rglob('*')]
    if any(p.is_symlink() for p in paths):raise ValueError('Private aliases forbidden')
    return (sum(p.stat().st_size for p in paths),sum(p.stat().st_blocks*512 for p in paths))


def write_bytes(path,body,prefix,exclusive=True,reserve=0):
    logical,allocated=private_usage(prefix);block=max(4096,os.statvfs(prefix).f_frsize)
    if max(logical+len(body)+block,allocated+((len(body)+block-1)//block)*block+block)+reserve>CAP:raise ValueError('Returned bytes/header/directory exceed shared private cap; not saved')
    with path.open('xb' if exclusive else 'wb') as stream:stream.write(body)
    os.chmod(path,0o600)


def save_array(path,raw,prefix):
    if not isinstance(raw,np.ndarray) or raw.dtype.kind not in 'biufc' or raw.nbytes>CAP:raise ValueError('Unsupported/oversize return cannot be preserved within private cap')
    buffer=io.BytesIO();np.save(buffer,raw,allow_pickle=False);body=buffer.getvalue()
    write_bytes(Path(path),body,Path(prefix),reserve=262144)
    return {'bytes':len(body),'sha256':hashlib.sha256(body).hexdigest(),'shape':list(raw.shape),'dtype':raw.dtype.str}


def write_json(path,value,prefix):
    body=(json.dumps(safe_json(value),separators=(',',':'),allow_nan=False)+'\n').encode()
    if len(body)>65536:raise ValueError('Compact private JSON cap exceeded')
    pending=path.with_suffix('.pending');write_bytes(pending,body,prefix);pending.replace(path)


def runner(plan,protocol_sha256):
    """Called only by the root-reviewed stage orchestrator, never on import."""
    if (plan.get('schema')!='ram_erk_prediction_plan_v2' or plan.get('status')!='FROZEN'
            or plan.get('source')!=SOURCE or plan.get('private_directory')!=PRIVATE
            or plan.get('prediction_contract')!=prediction_contract()
            or len(protocol_sha256)!=64 or plan.get('input_sha256',{}).get(SOURCE)!=SOURCE_SHA):raise ValueError('Exact frozen model-only prediction contract required')
    if sha(ROOT/'scripts/predict_ram_erk_v1.py')!=V1_SHA:raise ValueError('Immutable V1 worker changed')
    for name,digest in plan['input_sha256'].items():
        path=Path(name) if Path(name).is_absolute() else ROOT/name
        if path.suffix.lower() in ('.xlsx','.xls','.mat'):raise ValueError('Model worker never opens response/assay files')
        if path.is_symlink() or sha(path)!=digest:raise ValueError('Prediction input changed: '+name)
    prefix=Path(PRIVATE);directory=prefix/'native'
    if directory.exists() or directory.is_symlink():raise ValueError('Fresh native subtree required')
    os.umask(0o077)
    if not prefix.exists():prefix.mkdir(mode=0o700)
    if prefix.is_symlink() or prefix.stat().st_uid!=1000 or prefix.stat().st_mode&0o777!=0o700:raise ValueError('Private owned700 prefix required')
    directory.mkdir(mode=0o700)
    metadata={'schema':'ram_native_progress_v2','protocol_sha256':protocol_sha256,'source_sha256':SOURCE_SHA,
        'prediction_contract':prediction_contract(),'species':None,'arrays':{},'initial_vector_sha256':{},'stage':'initializing'}
    result={'schema':'ram_native_predictions_v2','passed':False,'protocol_sha256':protocol_sha256,
        'prediction_curves':{key:[None]*9 for key in INITIALIZATIONS},'prediction_contrasts':{key:None for key in INITIALIZATIONS},
        'control_contrasts':{key:[0.]*11 for key in INITIALIZATIONS},'completed_runs':[],
        'checks':{},'convergence':{},'array_inventory':metadata['arrays'],'failure':None,
        'scope':'Native ppERKnuc concentration contrasts under explicit initialization/clock hypotheses; no assay reader, fit, physical reporter or cell-context reconstruction.'}
    write_json(directory/'metadata.json',metadata,prefix)
    started=time.monotonic();species=None;rhs=None;source_initial=None;records={};warmups={}
    try:
        # These imports activate no engine; the constructor remains below the
        # frozen contract, byte authentication and fresh-output guards.
        sys.path.insert(0,str(ROOT/'src'))
        from vhcell.signaling_sparse import ConcentrationRHS,integrate_sparse
        sbml=(ROOT/SOURCE).read_text()
        def one(name,tolerance,times,carry=None,dose=0.):
            nonlocal species,rhs,source_initial
            metadata['stage']=name;write_json(directory/'metadata.json',metadata,prefix)
            rhs=ConcentrationRHS(sbml,{n:0. for n in LIGANDS})
            names=list(rhs.species)
            if len(names)!=1196 or len(set(names))!=1196 or 'ppERKnuc' not in names or not set(LIGANDS)<=set(names):raise ValueError('Exact native1196 identity/observer required')
            if species is None:species=names;metadata['species']=names
            if names!=species:raise ValueError('Native engine state order changed')
            fresh=rhs.initial_state
            if source_initial is None:
                metadata['arrays']['source_initial.npy']=save_array(directory/'source_initial.npy',fresh,prefix)
                source_initial=fresh.copy();metadata['source_initial_vector_sha256']=vector_sha(source_initial)
                write_json(directory/'metadata.json',metadata,prefix)
            if fresh.dtype!=np.float64 or fresh.shape!=(1196,) or not np.isfinite(fresh).all() or any(fresh[species.index(n)]!=0 for n in LIGANDS):raise ValueError('Actual all-seven-zero source initializer required')
            if vector_sha(fresh)!=metadata['source_initial_vector_sha256']:raise ValueError('Fresh constructor initializer changed')
            base=source_initial if carry is None else carry
            initial=reset_ligands(base,species,dose)
            nonligands=[i for i,n in enumerate(species) if n not in LIGANDS]
            if not np.array_equal(initial[nonligands],base[nonligands]):raise ValueError('Nonligand reset/carry changed')
            rhs.initial_state=initial.copy()  # Preserve signed nonligand carry.
            before=vector_sha(initial)
            if vector_sha(rhs.initial_state)!=before:raise ValueError('Preset initial copy changed')
            metadata['initial_vector_sha256'][name]=before
            write_json(directory/'metadata.json',metadata,prefix)
            options=TOLERANCES[tolerance]
            trace=integrate_sparse(rhs,np.asarray(times,dtype=float),relative_tolerance=options['rtol'],
                absolute_tolerance=options['atol'],jacobian_mode='fixed')
            raw=trace['trajectory']
            # Preserve every returned numeric value before success/shape/domain checks.
            metadata['arrays'][name+'.npy']=save_array(directory/(name+'.npy'),raw,prefix)
            write_json(directory/'metadata.json',metadata,prefix)
            result['completed_runs'].append(name)
            if vector_sha(initial)!=before or vector_sha(rhs.initial_state)!=before:raise ValueError('Initial input mutated during integration')
            result['checks'][name]=assess_return(raw,times,species,initial,rtol=options['rtol'],atol=options['atol'])
            result['checks'][name].update(solver_success=bool(trace['success']),message=str(trace['message']),
                nfev=int(trace['nfev']),njev=int(trace['njev']),nlu=int(trace['nlu']),actual_rhs_calls=int(trace['actual_rhs_calls']),initial_input_unchanged=True,initial_vector_sha256=before)
            returned=raw.copy()
            del rhs;rhs=None;gc.collect()
            if not trace['success'] or not result['checks'][name]['passed']:raise ValueError('Native numerical/domain check failed: '+name)
            return returned
        for tolerance in TOLERANCES:
            warmups[tolerance]=one('warmup_'+tolerance,tolerance,[0.,14400.])
        result['warmup_convergence']=compare_returns(warmups['standard'],warmups['tight'],species)
        if not result['warmup_convergence']['passed']:raise ValueError('Warmup convergence failed')
        for init in INITIALIZATIONS:
            for dose_index,dose in enumerate(DOSES):
                for tolerance in TOLERANCES:
                    name=f'{init}_dose{dose_index:02d}_{tolerance}'
                    carry=warmups[tolerance][-1,1:].copy() if init=='withdrawal4h' else None
                    records[tolerance]=one(name,tolerance,list(range(0,3601,360)),carry,dose)
                    if tolerance=='tight':result['prediction_curves'][init][dose_index]=records[tolerance][:,1+species.index('ppERKnuc')].tolist()
                key=f'{init}_dose{dose_index:02d}'
                result['convergence'][key]=compare_returns(records['standard'],records['tight'],species)
                if not result['convergence'][key]['passed']:raise ValueError('Full native convergence failed: '+key)
            curves=np.asarray(result['prediction_curves'][init],dtype=float)
            result['prediction_contrasts'][init]=media_contrasts(curves).tolist()
        result['passed']=True
    except Exception as error:result['failure']={'type':type(error).__name__,'message':str(error)}
    finally:
        if rhs is not None:del rhs;gc.collect()
        result['elapsed_seconds']=time.monotonic()-started
        try:
            for name,digest in plan['input_sha256'].items():
                path=Path(name) if Path(name).is_absolute() else ROOT/name
                if sha(path)!=digest:raise ValueError('Input changed after model stage: '+name)
            result['all_pins_unchanged_after']=True
        except Exception as error:result.update(passed=False,integrity_failure=str(error))
        metadata['stage']='complete' if result['passed'] else 'failed';metadata['failure']=result['failure']
        write_json(directory/'metadata.json',metadata,prefix)
        result['metadata_sha256']=sha(directory/'metadata.json')
        write_json(directory/'native_result.json',result,prefix)
    return result

"""Issue the actual two registered eight-member public regressors under the shared scientific allocation."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def run(folder,physical,engine,site,target_marker='p21'):
    stage=folder/'public';stage.mkdir(exist_ok=True);packet=folder/(site+'_packet.npz');prior=json.loads(packet.with_suffix('.json').read_text());cache=Path(json.loads((physical/'f76_fast_original/hydrated_originals.json').read_text())['directory'])
    if prior['packet']!=sha(packet) or prior.get('query_'+target_marker+'_read',0):raise ValueError('Different calibration packet')
    source=physical/'erk_equal_input/source/41';sys.path.insert(0,str(source));official=source/('repeat_kumo_regression.py' if engine=='kumo_medium' else 'repeat_tabicl_regression.py')
    if sha(official)!=sha(Path(__file__).with_name(official.name)):raise ValueError('Changed original public function')
    with np.load(packet) as b:x=b['x'];y=b['y'];q=b['q'];ids=b['ids'];train=b['train_ids']
    if set(train)&set(ids):raise ValueError('Overlapping optical cells')
    checks=[];raw_quantiles=[]
    with open('/tmp/vcell-balanced-erk-reference.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        def yield_core():
            fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(.025);fcntl.flock(lock,fcntl.LOCK_EX)
        import torch
        torch.set_num_threads(2)
        if engine=='kumo_medium':
            import repeat_kumo_regression as public
            checkpoint=public.CHECKPOINTS['medium'];native=public.summarize_quantiles
            def observe(values):
                summaries=native(values);np.testing.assert_array_equal(summaries['median'],values[:,499]);np.testing.assert_array_equal(summaries['quantile_average'],values.mean(axis=1));raw_quantiles.append(values.copy());checks.append(len(values));yield_core();return summaries
            public.summarize_quantiles=observe;answer=public.kumo_predict(x,y,q,cache/'hub',size='medium',device='cpu',n_estimators=8,chunk=256)
        else:
            import repeat_tabicl_regression as public
            from tabicl import TabICLRegressor
            native=TabICLRegressor.predict;weights=cache/'tabicl-regressor-v2-20260212.ckpt';checkpoint=sha(weights)
            original=json.loads((physical/'f76_fast_original/hydrated_originals.json').read_text())['items'][weights.name]['sha256']
            if checkpoint!=original:raise ValueError('Different TabICL checkpoint')
            def observe(estimator,features,**kwargs):
                preds=native(estimator,features,**kwargs)
                if set(preds)!={'mean','median'}:raise ValueError('Unexpected public functionals')
                checks.append(len(features));yield_core();return preds
            TabICLRegressor.predict=observe;answer=public.tabicl_predict(x,y,q,str(weights),'cpu',8,query_batch_size=192)
    labels=sorted(answer);values=np.column_stack([answer[n] for n in labels])
    if sum(checks)!=len(ids) or values.shape!=(len(ids),2) or not np.isfinite(values).all():raise ValueError('Incomplete original')
    target=stage/(site+'_'+engine+'.npz');fields=dict(ids=ids,train_ids=train,names=np.array([engine+'/'+n for n in labels]),values=values)
    if raw_quantiles:fields['quantiles']=np.concatenate(raw_quantiles)
    part=target.with_suffix('.partial')
    with part.open('wb') as fp:np.savez_compressed(fp,**fields)
    part.replace(target);target.with_suffix('.json').write_text(json.dumps(dict(output=sha(target),packet=sha(packet),registration=sha(folder/'registration.md'),source=sha(official),weights=checkpoint,chunks=checks,estimators=8,**{'query_'+target_marker+'_read':0}),indent=2)+'\n');print(site,engine,values.shape,flush=True)


def dispatch(folder,physical):
    stage=folder/'public';stage.mkdir(exist_ok=True);info=physical/'f76_fast_original/hydrated_originals.json';cache=Path(json.loads(info.read_text())['directory']);nci=physical/'nci_serial_originals'
    # The previously authorized NCI field has resource priority.
    while not (nci/'verified.json').is_file():time.sleep(20)
    if (cache/'cache_verification.json').read_bytes()!=info.read_bytes():raise ValueError('Changed genuine public cache')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1',OMP_THREAD_LIMIT='1',MKL_NUM_THREADS='1',OMP_WAIT_POLICY='PASSIVE',KMP_BLOCKTIME='0',HF_HUB_CACHE=str(cache/'hub'),HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(cache/'runtime'),VCELL_JOB_LOCK='/tmp/vcell-kumo-erk-resident-footprint.lock')
    for site in ('zurich','chapel_hill'):
        for engine in ('kumo_medium','tabicl'):
            if (stage/(site+'_'+engine+'.json')).exists():continue
            log=stage/(site+'_'+engine+'.log');guard=stage/(site+'_'+engine+'_footprint.json')
            with log.open('ab') as stream:subprocess.run([sys.executable,str(physical/'guard_job.py'),'1.5',str(guard),'/usr/bin/nice','-n','10',sys.executable,'-u',__file__,'run',str(folder),str(physical),engine,site],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    (stage/'complete.json').write_text(json.dumps({'fields':4,'rows':2*(97+1024),'native_outputs_per_fit':2})+'\n')


if __name__=='__main__':
    args=sys.argv[1:];f=Path(args[1]);p=Path(args[2]);(dispatch(f,p) if args[0]=='dispatch' else run(f,p,args[3],args[4]))

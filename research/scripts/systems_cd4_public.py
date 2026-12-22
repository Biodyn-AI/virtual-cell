"""Study 895. One historical laboratory, one offline eight-member public model."""
import importlib.util
import sys
import time
import numpy as np
from scripts import systems_protein_cd8_inputs as inputs

ROOT=inputs.BASE/'2026-12-19-systems-cd4-public'
CONTROLS='32d23d17c600b95052b74b8b429c2bca1ea042e1d7e443e83adf2933ac53cdec'
MODELS=('tabicl','dpt')
SITES=inputs.SITES
METHODS=[model+'8_'+name for model in MODELS for name in ('centered','adjusted','tied')]


def controls():
    path=inputs.checked(inputs.BASE/'2026-12-17-five-public/controls.py',CONTROLS)
    spec=importlib.util.spec_from_file_location('offline_366',path)
    runtime=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    return runtime


def authenticate(path,pin):
    for name,value in inputs.read(ROOT/path,pin).items():
        inputs.checked(inputs.REPO/name,value)


def matrices(x,y,q):
    blocks=[inputs.features(u,v) for u,v in zip(x,q,strict=True)]
    train=np.vstack([b[:128] for b in blocks])
    target=np.concatenate([inputs.ranks(a) for a in y])
    query=np.vstack([b[128:] for b in blocks])
    inputs.check(x.shape==(len(q),128,6) and y.shape==(len(q),128),'Unexpected input size')
    return train,target,query


def predict(engine,kind,x,y,q):
    if kind=='tabicl':
        model=engine.regressor(model_path=str(engine.assets/'tabicl-regressor-v2-20260212.ckpt'),
                allow_auto_download=False,device='cpu',n_estimators=8,batch_size=1,kv_cache=True,
                n_jobs=1,use_fa3=False,offload_mode=False,random_state=42)
        model.fit(x.copy(),y.copy())
        values=np.concatenate([np.asarray(model.predict(q[i:i+512],output_type='mean')).ravel()
                               for i in range(0,len(q),512)])
    elif kind=='dpt':
        model=engine.dpt_constructor(model_weight_path=str(engine.assets/'tabdpt1_3.safetensors'),
                device='cpu',use_flash=False,compile=False,verbose=False)
        model.fit(x.copy(),y.copy())
        values=model.predict(q.copy(),n_ensembles=8,context_size=len(x),batch_size=4096,
                             seed=42,output_type='mean')
    else:
        raise ValueError('Unknown engine')
    raw=np.asarray(values,dtype=float).reshape(-1)
    inputs.check(raw.shape==(len(q),) and np.isfinite(raw).all(),'Incomplete public forecast')
    return raw


def issue(site,kind,lock):
    inputs.check(site in SITES and kind in MODELS,'Unregistered site or engine')
    authenticate('program.json',lock)
    out=ROOT/'estimates'/(site+'_'+kind)
    inputs.check(not out.with_suffix('.npz').exists(),'Existing forecast')
    started=time.time()
    inputs.guard(11_900_000_000)
    x,y,q,ids,ends,_,ref=inputs.cohort(site)
    train,target,query=matrices(x,y,q)
    runtime=controls().offline()
    print('Ready',site,kind,len(train),len(query),time.time(),flush=True)
    raw=predict(runtime,kind,train,target,query)
    peak=inputs.guard(11_900_000_000)
    path=out.with_suffix('.npz')
    with path.open('xb') as f:
        np.savez(f,ids=ids,ends=ends,raw=raw,reference_ids=ref)
    info=dict(study=895,site=site,engine=kind,lock=lock,file=inputs.sha(path),
              source=inputs.PIN,marker=inputs.INPUT,ensembles=8,peak=peak,
              started=started,completed=time.time())
    return inputs.write(out.with_suffix('.json'),info)


if __name__=='__main__':
    print('Saved',*sys.argv[1:3],issue(*sys.argv[1:]),flush=True)

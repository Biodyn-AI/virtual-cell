"""Historical CD8 input and optional signed TabICLv2 run. Never read a query CD4."""
from pathlib import Path
import gc
import hashlib
import importlib.util
import json
import resource
import subprocess
import sys
import time

import numpy as np
from scipy.optimize import isotonic_regression
from scipy.stats import rankdata

from scripts.repeat_percentile_projection import project

BASE=Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses')
ROOT=BASE/'2026-12-19-systems-protein-cd8'
REPO=Path(__file__).resolve().parents[1]
BANK=BASE/'2026-12-17-five-bank'
PREV=BASE/'2026-12-19-systems-protein-states/cd4'
INPUT='2c86b7c2bbeb03aae6ca313d01f8b1c542c7c6dc738b6ed2f95c349968c5850a'
OLD='db3d914f4b41402fdf6d6b7ff11e82cd36e226eeb5e7cfaecad602645a7e1a19'
PIN='6de6fcfca6fda42aee45db1cd72fd0a1b179fdea294e3a0e313d926c80c07399'
SITES=['Stanford','Berlin','Miami','Melbourne','CAVA','Immuno']
PUBLIC=['tabicl_centered','tabicl_adjusted','tabicl_tied']


def check(ok,why):
    if not ok:
        raise ValueError(why)


def sha(path):
    if path.is_symlink():
        raise ValueError('Symlink')
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def checked(path,pin):
    check(sha(path)==pin,'Digest changed '+path.name)
    return path


def read(path,pin):
    return json.loads(checked(path,pin).read_bytes())


def write(path,record):
    with path.open('x') as out:
        print(json.dumps(record,allow_nan=False,indent=2),file=out)
    return sha(path)


def guard(cap):
    while subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']).strip()!=b'1':
        time.sleep(5)
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    check(peak<cap,'Worker memory limit')
    return peak


def authenticate(path,pin):
    for name,value in read(ROOT/path,pin).items():
        checked(REPO/name,value)


def ranks(x):
    return (rankdata(x,axis=0)-.5)/len(x)


def features(x,q):
    check(x.ndim==2 and q.ndim==2 and x.shape[1]==q.shape[1]==6,'Require six channels')
    v=np.vstack((x,q))
    check(v.dtype.kind in 'ui' and v.min()>=0,'Invalid visible data')
    log=np.log1p(v.astype(float))
    z=(log-log[:len(x)].mean(0))/log[:len(x)].std(0).clip(.15)
    return np.column_stack((z,(ranks(v)-.5)*np.sqrt(12),log/2))


def diagnostic(marker,anchor,observed,beta):
    check(marker=='CD8' and observed.ndim==1 and anchor.shape==(len(observed),2),'Wrong marker')
    return project((anchor[:,0]+beta*(ranks(observed)-anchor[:,1]))[:,None])[:,0]


def manifest():
    m=read(BANK/'manifest.json',PIN)
    check(list(m['sites'])==SITES and m['targets'][:2]==['CD4','CD8'],'Invalid panel')
    return m['sites']


def cohort(site):
    """Return six-column reference and query arrays and only one reference outcome."""
    people=manifest()[site]
    f=read(PREV/'inputs/issued.json',INPUT)
    old=read(PREV/'CD8/issued.json',OLD)
    check(old['inputs']==INPUT and old['marker']=='CD8','Wrong earlier receipt')
    name=site+'_CD8.npz'
    with np.load(checked(PREV/'inputs'/name,f['files'][name])) as panel:
        check(str(panel['marker'])=='CD8','Expected CD8')
        measured=panel['extra']
        ids=panel['ids']
        anchor=panel['anchor']
        slope=float(panel['beta'])
        ends=panel['ends']
    with np.load(checked(PREV/'CD8'/(site+'.npz'),old['files'][site+'.npz'])) as earlier:
        np.testing.assert_array_equal(ids,earlier['ids'])
        signed=earlier['estimates'][:,0]
    x=[]
    q=[]
    target=[]
    reference_ids=[]
    start=0
    for (key,pin),end in zip(people.items(),ends,strict=True):
        with np.load(checked(BANK/'inputs'/(key+'.npz'),pin)) as raw:
            np.testing.assert_array_equal(raw['ids'],ids[start:end])
            check(not np.intersect1d(raw['ids'],raw['reference_ids']).size,'Duplicate cell')
            x.append(np.column_stack([raw['x'],raw['y'][:,1]]))
            target.append(raw['y'][:,0])
            reference_ids.append(raw['reference_ids'])
            q.append(np.column_stack([raw['query'],measured[start:end]]))
        d=diagnostic('CD8',anchor[start:end],measured[start:end],slope)
        np.testing.assert_allclose(d,signed[start:end],rtol=0.,atol=2.e-13)
        start=end
    check(start==len(ids) and all(t.shape==(128,6) for t in x),'Missing rows')
    return np.stack(x),np.stack(target),q,ids,ends,signed,np.stack(reference_ids)


def public_variants(raw,y):
    centered=raw-raw.mean()+.5
    corrected=.5+(centered-.5)*(len(y)/(len(y)-1))*((len(raw)-1)/len(raw))
    edges=np.r_[0,np.sort(ranks(y)).cumsum()/len(y)]
    average=np.diff(np.interp(np.linspace(0,1,len(raw)+1),np.linspace(0,1,len(y)+1),edges))*len(raw)
    order=np.argsort(corrected,kind='stable')
    tied=np.empty_like(raw)
    tied[order]=corrected[order]-isotonic_regression(corrected[order]-average).x
    return project(np.column_stack([centered,corrected,tied]))


def public(lock):
    authenticate('public.json',lock)
    out=ROOT/'public'
    out.mkdir()
    path=checked(BASE/'2026-12-17-five-public/controls.py',
                 '32d23d17c600b95052b74b8b429c2bca1ea042e1d7e443e83adf2933ac53cdec')
    spec=importlib.util.spec_from_file_location('offline_366',path)
    runtime=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    engine=runtime.offline()
    files={}
    for site in SITES:
        guard(3_500_000_000)
        x,y,q,ids,ends,_,_=cohort(site)
        block=[features(u,v) for u,v in zip(x,q,strict=True)]
        train=np.vstack([b[:128] for b in block])
        target=np.concatenate([ranks(a) for a in y])
        query=np.vstack([b[128:] for b in block])
        estimator=engine.regressor(model_path=str(engine.assets/'tabicl-regressor-v2-20260212.ckpt'),
                  allow_auto_download=False,device='cpu',n_estimators=1,batch_size=1,kv_cache=True,
                  n_jobs=1,use_fa3=False,offload_mode=False,random_state=42)
        estimator.fit(train,target)
        pieces=[]
        for i in range(0,len(ids),512):
            guard(3_500_000_000)
            pieces.append(np.asarray(estimator.predict(query[i:i+512],output_type='mean')).ravel())
        raw=np.concatenate(pieces).astype(float)
        pred=np.vstack([public_variants(v,r) for v,r in zip(np.split(raw,ends[:-1]),y,strict=True)])
        check(pred.shape==(len(ids),3) and np.isfinite(pred).all(),'Incomplete public forecast')
        filename=site+'.npz'
        with (out/filename).open('xb') as f:
            np.savez(f,ids=ids,ends=ends,raw=raw,pred=pred)
        files[filename]=sha(out/filename)
        del estimator
        gc.collect()
        print('Issued',site,time.strftime('%H-%M-%S',time.gmtime()),guard(3_500_000_000),flush=True)
    return write(out/'issued.json',dict(lock=lock,files=files,methods=PUBLIC,completed=time.time()))


if __name__=='__main__':
    print('Saved public',public(sys.argv[1]),flush=True)

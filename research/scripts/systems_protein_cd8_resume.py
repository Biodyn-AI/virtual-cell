"""Resume the two unissued one-member TabICLv2 jobs in fresh processes."""
import importlib.util
import sys
import time
import numpy as np
from scripts import systems_protein_cd8_inputs as inputs

FIRST={
    "Berlin.npz": "20fdd51d299a8d1010e529a9fa7e15ef28138f72720a57d722a38db08e57c42c",
    "Melbourne.npz": "3d45d3eecb91e7fc6bb21b2ab8ba6e2c375a93fc394d8232d6d047395a41b0fe",
    "Miami.npz": "f51f0075f3117b1068c0b66cc8887508003a7f6905d0455d7c6a40237faf02ee",
    "Stanford.npz": "550a12fc5bf11ba1194952107fa674a0ff388a7eecc262876b35cbe54e1a1448"
}
LOCK='547c13c7b23d4bf57bd45c5c1875f0e356fe86c29d3653eda1713d8f865f8c57'


def scalar(model,x,y,q):
    model.fit(x,y)
    pieces=[]
    for i in range(0,len(q),512):
        inputs.guard(4_600_000_000)
        pieces.append(np.asarray(model.predict(q[i:i+512],output_type='mean')).ravel())
    return np.concatenate(pieces).astype(float)


def resume(stage,pin):
    inputs.authenticate('resume.json',pin)
    folder=inputs.ROOT/'public'
    for name,value in FIRST.items():
        inputs.checked(folder/name,value)
    if stage=='join':
        files={}
        for site in inputs.SITES:
            _,y,_,ids,ends,_,_=inputs.cohort(site)
            name=site+'.npz'
            with np.load(folder/name) as f:
                np.testing.assert_array_equal(ids,f['ids'])
                np.testing.assert_array_equal(ends,f['ends'])
                raw=np.split(f['raw'],ends[:-1])
                p=np.vstack([inputs.public_variants(v,r) for v,r in zip(raw,y,strict=True)])
                inputs.check(p.shape==(len(ids),3) and np.isfinite(p).all(),'Incomplete forecasts')
                np.testing.assert_allclose(p,f['pred'],atol=2.e-13,rtol=0.)
            files[name]=inputs.sha(folder/name)
        return inputs.write(folder/'issued.json',dict(lock=LOCK,recovery=pin,methods=inputs.PUBLIC,
                                                     files=files,completed=time.time()))
    inputs.check(stage in inputs.SITES[4:],'Ineligible recovery site')
    path=inputs.checked(inputs.BASE/'2026-12-17-five-public/controls.py',
                 '32d23d17c600b95052b74b8b429c2bca1ea042e1d7e443e83adf2933ac53cdec')
    spec=importlib.util.spec_from_file_location('offline_366',path)
    runtime=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    engine=runtime.offline()
    x,y,q,ids,ends,_,_=inputs.cohort(stage)
    block=[inputs.features(u,v) for u,v in zip(x,q,strict=True)]
    estimator=engine.regressor(model_path=str(engine.assets/'tabicl-regressor-v2-20260212.ckpt'),
              allow_auto_download=False,device='cpu',n_estimators=1,batch_size=1,kv_cache=True,
              n_jobs=1,use_fa3=False,offload_mode=False,random_state=42)
    raw=scalar(estimator,np.vstack([b[:128] for b in block]),np.concatenate([inputs.ranks(a) for a in y]),
               np.vstack([b[128:] for b in block]))
    pred=np.vstack([inputs.public_variants(v,r) for v,r in zip(np.split(raw,ends[:-1]),y,strict=True)])
    dest=folder/(stage+'.npz')
    print(stage,inputs.guard(4_600_000_000),flush=True)
    with dest.open('xb') as f:
        np.savez(f,ids=ids,ends=ends,raw=raw,pred=pred)
    return inputs.sha(dest)


if __name__=='__main__':
    print('Saved',sys.argv[1],resume(*sys.argv[1:]),flush=True)

"""Supplemental single-member TabDPT comparator with identical CD8 features."""
import importlib.util
import sys
import time
import numpy as np
from scripts.systems_protein_cd8_inputs import (authenticate,cohort,features,ranks,checked,guard,
        public_variants,write,sha,check,ROOT,BASE,SITES)

METHODS=['dpt_centered','dpt_adjusted','dpt_tied']


def dpt(model,x,y,q):
    model.fit(x.copy(),y.copy())
    raw=model.predict(q.copy(),n_ensembles=1,context_size=len(x),batch_size=4096,seed=42,
                      output_type='mean')
    return np.asarray(raw,dtype=float).reshape(-1)


def issue(lock):
    authenticate('dpt.json',lock)
    out=ROOT/'dpt'
    out.mkdir()
    path=checked(BASE/'2026-12-17-five-public/controls.py',
                 '32d23d17c600b95052b74b8b429c2bca1ea042e1d7e443e83adf2933ac53cdec')
    spec=importlib.util.spec_from_file_location('offline_366',path)
    runtime=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    engine=runtime.offline()
    model=engine.dpt_constructor(model_weight_path=str(engine.assets/'tabdpt1_3.safetensors'),
                                 device='cpu',use_flash=False,compile=False,verbose=False)
    files={}
    for site in SITES:
        guard(3_300_000_000)
        x,y,q,ids,ends,_,_=cohort(site)
        block=[features(u,v) for u,v in zip(x,q,strict=True)]
        raw=dpt(model,np.vstack([b[:128] for b in block]),np.concatenate([ranks(a) for a in y]),
                np.vstack([b[128:] for b in block]))
        pred=np.vstack([public_variants(v,r) for v,r in zip(np.split(raw,ends[:-1]),y,strict=True)])
        check(pred.shape==(len(ids),3) and np.isfinite(pred).all(),'Incomplete DPT forecast')
        filename=site+'.npz'
        with (out/filename).open('xb') as f:
            np.savez(f,ids=ids,ends=ends,raw=raw,pred=pred)
        files[filename]=sha(out/filename)
        print('Issued',site,time.strftime('%H-%M-%S',time.gmtime()),guard(3_300_000_000),flush=True)
    return write(out/'issued.json',dict(lock=lock,files=files,methods=METHODS,completed=time.time()))


if __name__=='__main__':
    print('Saved dpt',issue(sys.argv[1]),flush=True)

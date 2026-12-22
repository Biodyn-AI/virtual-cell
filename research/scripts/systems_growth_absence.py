"""1008. Predict the benefit of switching on dense historical line patterns."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scripts import systems_growth_absence_support as support
from scripts.systems_growth_transport import unique

base,grid,prior = support.base,support.grid,support.prior
PLAN,PARENT,OUT = support.PLAN,support.PARENT,support.OUT
GATE = 'c12bca68ff5e4a68ff3ed945d887928b3e2b17cffbffeb33eb6772feb8627a7d'
CHECK = '2ed404ed438c042a8099f4a0d2974af3230d2edf582e1f0a3f695463e9ebf9fd'
MODES = ['count','rotated','basic','no_high','linear','direct','hard','unguarded','proxy','full']
NAMES = [k+'1008' for k in MODES[:-1]]+['absence1008']


def eligibility():
    ledger = OUT/'eligibility/eligibility.json'
    audit = OUT/'support_review.json'
    assert __debug__ and base.digest(ledger)==GATE and base.digest(audit)==CHECK
    records,review = map(json.loads,[ledger.read_text(),audit.read_text()])
    assert review['eligibility']==GATE and records['eligible'] and review['eligible']
    assert records['parent']==review['prior']==PARENT and records['panels']==review['panels']
    assert records['plan']==PLAN==base.digest(Path('docs/systems_growth_absence_plan.md'))
    assert base.digest(Path(support.__file__))==records['code']
    assert base.digest(Path('scripts/systems_growth_absence_check.py'))==review['reviewer']
    for f,d in records['files'].items():
        assert base.digest(ledger.parent/f)==d
    return records


def design(s,n,features,a,b,mode):
    high,low = np.maximum(s[:,1],s[:,4]),np.minimum(s[:,1],s[:,4])
    shift = abs(s[:,1::3]-.5*(s[:,::3]+s[:,2::3])).max(1)
    x = np.column_stack([np.ones(len(n)),high>110.,(high-100.)/20.,(low-60.)/40.,(n-54.)/5.,
                         (a-65.)/35.,(b-a)/5.,abs(b-a)/5.,shift/20.]).clip(-2.,2.)
    if mode=='basic':
        return x
    rate,_,ess,mean = features[:,2 if mode=='rotated' else 1].T
    count = features[:,0,0]
    z = np.column_stack([count,rate,4.*(rate-count),mean/12.,np.log(np.maximum(ess,1.))/6.]).clip(-2.,2.)
    if mode=='count':
        z = z[:,:1]
    core = np.delete(x,[1,2],axis=1) if mode=='no_high' else x
    terms = {'linear':[],'no_high':[6,5]}.get(mode,[1,6,5])
    return np.column_stack([core,z,*[x[:,[k]]*z for k in terms]])


def learn(x,w,y,a,b):
    benefit = (abs(a-y)-abs(b-y))/np.maximum(1.,abs(a-b))
    matrix = x.T*w
    return np.linalg.solve(matrix@x+.02*np.diag(np.arange(x.shape[1])!=0),matrix@benefit)


def apply(default,a,b,valid,margin,mode):
    start = a if mode=='proxy' else default
    if mode=='direct':
        return np.where(valid,b,default)
    agree = (b-a)*(b-start)>0.
    use = valid if mode=='unguarded' else valid&agree
    amount = (margin>0.) if mode=='hard' else margin.clip(0.,1.)
    return np.where(use,start+amount*(b-start),start)


def identity(values):
    try:
        unique(values)
    except ValueError as exc:
        if str(exc)!='Duplicate nominee':
            raise
        return True
    return False


def issue():
    eligibility()
    banks = prior.load(PARENT)
    ids,p,y,_,s,n = prior.src.training(banks)
    frames,weights,keep = [],[],[]
    for phase in ('development','held'):
        for site in ('FF','FG'):
            with np.load(OUT/'eligibility'/(site+'_'+phase+'.npz')) as file:
                q = base.roster(site,phase)
                np.testing.assert_array_equal(q.center,file['ids'])
                if phase=='development':
                    frames.append(q)
                weights.append(file['weights'])
                keep.append(file['selected'])
    z,ok = np.vstack(weights),np.concatenate(keep)
    np.testing.assert_array_equal(ok,support.usable(n,z))
    m = len(y)
    train = np.flatnonzero(ok[:m])
    rows = pd.concat(frames,ignore_index=True)
    np.testing.assert_array_equal(rows.center,ids)
    mass = prior.src.calibration.original.balance(rows.iloc[train])
    a,b = p[:,4:7].mean(1),p[:,[2,8]].mean(1)
    defaults = [banks[site][2][:,banks[site][1].index('copula998')] for site in ('FF','FG')]
    default = np.concatenate(defaults)
    betas,margins,predictions = {},{},[]
    for mode in MODES:
        key = mode if mode in MODES[:5] else 'full'
        if key not in betas:
            x = design(s,n,z,a,b,key)
            betas[key] = learn(x[train],mass,y[train],a[train],b[train])
            margins[key] = x[m:]@betas[key]
        predictions.append(apply(default,a[m:],b[m:],ok[m:],margins[key],mode))
    directory = OUT/'issued'
    directory.mkdir()
    np.savez(directory/'training.npz',ids=ids,train=train,mass=mass,**betas)
    files = {'training.npz':base.digest(directory/'training.npz')}
    issued = np.column_stack(predictions)
    assert np.isfinite(issued).all() and issued.shape==(15147,10)
    duplicate = {}
    i = 0
    for site in ('FF','FG'):
        rows,labels,pred = banks[site]
        j = i+len(rows)
        values = issued[i:j]
        duplicate[site] = identity(np.column_stack([pred,values]))
        np.testing.assert_array_equal(b[m+i:m+j],pred[:,[labels.index('direct891'),labels.index('grid974')]].mean(1))
        path = directory/(site+'.npz')
        np.savez(path,ids=rows.center.to_numpy(),names=NAMES,values=values,donors=n[m+i:m+j],
                 supported=ok[m+i:m+j],proxy=a[m+i:m+j],challenger=b[m+i:m+j],
                 margin=margins['full'][i:j])
        files[path.name] = base.digest(path)
        print(site,len(rows),int(ok[m+i:m+j].sum()),int(np.count_nonzero(values[:,-1]!=default[i:j])),flush=True)
        i = j
    record = dict(study=1008,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                  history=grid.HISTORY,gate=GATE,review=CHECK,duplicate=duplicate,numpy=np.__version__)
    path = directory/'issued.json'
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(base.digest(path))


if __name__=='__main__':
    issue()

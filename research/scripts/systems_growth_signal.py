"""1003. Infer one growth value from correlated, noisy historical estimates."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import ndtr, stdtr, softmax
from scripts import systems_growth_copula_score as prior
from scripts.systems_growth_transport import unique

base,grid = prior.base,prior.src.grid
calibration = prior.src.prior.src
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-signal'
PLAN = '42173f90e603ac2a3f530df4677709174768ec371411f070c27794ea54fcf307'
PARENT = 'e50bf85371cd2a6e1c34c1b5013f1642769f3bb6cbac15a4d225576cdb1a62e3'
MODES = ['gaussian','pooled','no_high','no_flank','no_support','independent',
         'prior','no_bias','expectation','full']
NAMES = [k+'1003' for k in MODES[:-1]]+['signal1003']


def context(s,n,mode):
    center = s[:,1::3]
    flanks = (s[:,::3]+s[:,2::3])/2.
    components = [(center.max(1)-95.)/20.,(center.min(1)-30.)/60.,
                  abs(center-flanks).max(1)/20.,(n-30.)/25.]
    drop = dict(no_high=0,no_flank=2,no_support=3)
    weights = np.ones((len(n),1))
    for j,value in enumerate(components):
        if mode=='pooled' or j==drop.get(mode):
            continue
        x = value.clip(0.,1.)
        weights = (weights[:,:,None]*np.column_stack([1.-x,x])[:,None]).reshape(len(n),-1)
    np.testing.assert_allclose(weights.sum(1),1.)
    return weights


def estimate(errors,w,gate,steps=8):
    k = errors.shape[1]
    states = []
    for probability in gate.T:
        weights = w*(probability+.015)
        weights /= weights.sum()
        mass = weights
        for j in range(steps+1):
            mu = mass@errors/mass.sum()
            diff = errors-mu
            scatter = (diff.T*mass)@diff+np.eye(k)
            if j<steps:
                distance = ((diff@np.linalg.inv(scatter))*diff).sum(1)
                mass = weights*(5.+k)/(5.+distance)
        states.append((mu,scatter))
    return tuple(map(np.stack,zip(*states)))


def predict(x,gate,means,scatter,mode):
    if mode=='no_bias':
        means = np.zeros_like(means)
    if mode=='independent':
        scatter = scatter*np.eye(x.shape[1])
    precision = np.linalg.inv(scatter)
    a = precision.sum((1,2))
    t = np.einsum('ijk,jk->ij',x[:,None]-means,precision.sum(1))/a
    diff = x[:,None]-means-t[:,:,None]
    d = np.einsum('ijk,jkl,ijl->ij',diff,precision,diff)
    df = 5.+x.shape[1]-1
    gaussian = mode=='gaussian'
    scale = np.sqrt((1. if gaussian else (5.+d)/df)/a)
    terms = d if gaussian else df*np.log1p(d/5.)
    likelihood = -.5*(terms+np.linalg.slogdet(scatter)[1]+np.log(a))
    with np.errstate(divide='ignore'):
        posterior = gate if mode=='prior' else softmax(np.log(gate)+likelihood,axis=1)
    if mode=='expectation':
        return (posterior*t).sum(1)
    # A branch with zero probability has no role in the median.
    lo,hi = t.min(1),t.max(1)
    for _ in range(48):
        h = (lo+hi)/2.
        z = (h[:,None]-t)/scale
        cdf = ndtr(z) if gaussian else stdtr(df,z)
        above = (posterior*cdf).sum(1)>.5
        hi,lo = np.where(above,h,hi),np.where(above,lo,h)
    return (lo+hi)*.5


def training(banks):
    frames,readings,donors,targets = [],[],[],[]
    path = base.release('nci_replicates_historical',base.FEATURE,'2026-12-17-nci-replicates/')
    for phase in ('development','held'):
        for j,site in enumerate(('FF','FG')):
            rows,x,_,_ = base.packet(site,phase)
            if phase=='development':
                frames.append(rows)
                with np.load(path(site+'_development.npz')) as z:
                    targets.append(z['y'])
            else:
                base.separate(frames[j],rows)
                np.testing.assert_array_equal(rows.center,banks[site][0].center)
            with np.load(prior.src.OUT/'issued'/(site+'_'+phase+'.npz')) as z:
                np.testing.assert_array_equal(rows.center,z['ids'])
                np.testing.assert_array_equal(x[:,86:88],np.sort(z['singles'][:,1::3])[:,::-1])
                readings.append(z['singles'])
                donors.append(z['donors'])
    frame = pd.concat(frames,ignore_index=True)
    with np.load(calibration.OUT/'issued/training.npz') as z:
        np.testing.assert_array_equal(frame.center,z['ids'])
        p = z['p']
    for i,study in [(4,calibration.linked),(7,calibration.original)]:
        np.testing.assert_array_equal(calibration.trains(frame,study),p[:,i:i+3])
    y = np.concatenate(targets)
    assert p.shape==(62017,10) and len(frame)==len(y)==46870
    return frame.center.to_numpy(),p,y,calibration.original.balance(frame),np.vstack(readings),np.concatenate(donors)


def issue():
    assert __debug__ and base.digest(Path('docs/systems_growth_signal_plan.md'))==PLAN
    banks = prior.load(PARENT)
    ids,p,y,w,s,n = training(banks)
    root = OUT/'issued'
    root.mkdir()
    m = len(y)
    states,raw,files = {},[],{}
    for mode in MODES:
        key = mode if mode in MODES[:5] else 'full'
        gate = context(s,n,key)
        if 'mean_'+key not in states:
            mu,cov = estimate(p[:m]-y[:,None],w,gate[:m],0 if key=='gaussian' else 8)
            states['mean_'+key],states['scatter_'+key] = mu,cov
        raw.append(predict(p[m:],gate[m:],states['mean_'+key],states['scatter_'+key],mode))
        print(mode,len(raw[-1]),flush=True)
    np.savez(root/'training.npz',ids=ids,**states)
    files['training.npz'] = base.digest(root/'training.npz')
    predictions = np.column_stack(raw)
    start = 0
    for site in ('FF','FG'):
        rows,labels,pred = banks[site]
        stop = start+len(rows)
        values = predictions[start:stop]
        assert values.shape==(len(rows),10) and np.isfinite(values).all()
        unique(np.column_stack([pred,values]))
        name = site+'.npz'
        np.savez(root/name,ids=rows.center.to_numpy(),names=NAMES,values=values,
                 donors=n[m+start:m+stop],high=s[m+start:m+stop,1::3].max(1))
        files[name] = base.digest(root/name)
        start = stop
    assert start==len(predictions)
    info = dict(study=1003,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                history=grid.HISTORY,numpy=np.__version__)
    receipt = root/'issued.json'
    receipt.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print(base.digest(receipt))


if __name__=='__main__':
    issue()

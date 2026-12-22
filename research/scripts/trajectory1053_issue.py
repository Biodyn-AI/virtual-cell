"""1053. Fit shared trajectories without reading a receiving program's changes."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.special import softmax

from scripts import early1050_issue as pulse
from scripts import systems_pause_verify as old

PLAN = 'eab5918b869fc1461a9e845eca6e44495cccf62581afb740c0c2186a38fbe2c3'
EARLY = '7cc69652bcac67870151701b299a8d8b77a0915963060f1314cabac02d8c37f2'
RECEIVERS = {'Kiselev':['GSE69822'],'Weizmann':['GSE33538','GSE53405']}
AUX = 'GSE14987'
CLASSES = [(s,l,n) for s,l in [(0.,1.)]+[(s,l) for s in (.12,.3,.75,1.8) for l in (.48,1.3)]
           for n in (.6,1.,2.,6.)]
NAMES = ['1053.'+k for k in ('mixture','zero_mean','parent','empirical','no_aux','independent',
                              'gaussian','half','large','kernel','shrunk','nearest','wolfer','flat')]


def sources(receiver):
    if receiver not in RECEIVERS:
        raise ValueError('Unknown program')
    return [s for lab,v in RECEIVERS.items() if lab!=receiver for s in v]+[AUX]


def kernel(t,q,length):
    shape = np.outer(-np.expm1(-t/22),-np.expm1(-q/22))
    dt = np.subtract.outer(np.log(15+t),np.log(15+q))
    return shape*np.exp(-.5*(dt/length)**2)


def infer(y,t,groups,noise,q,correlation=.45,classes=CLASSES):
    """Reuse a single batch of small solves for all genes sharing a missingness pattern."""
    t,groups,noise,q = map(np.asarray,(t,groups,noise,q))
    cov = np.outer(noise,noise)*(correlation*np.equal.outer(groups,groups)
                                +(1-correlation)*np.eye(len(t)))
    matrices = np.stack([s*s*kernel(t,t,l)+n*n*cov for s,l,n in classes])
    cross = np.stack([s*s*kernel(t,q,l) for s,l,n in classes])
    patterns,membership = np.unique(np.isfinite(y),axis=0,return_inverse=True)
    evidence = np.zeros((len(y),len(classes)))
    forecasts = np.zeros((*evidence.shape,len(q)))
    for i,mask in enumerate(patterns):
        if not mask.any():
            continue
        rows = np.flatnonzero(membership==i)
        y0 = y[rows][:,mask]
        obs = matrices[:,mask][:,:,mask]
        sign,ld = np.linalg.slogdet(obs)
        assert np.all(sign==1)
        rhs = np.broadcast_to(y0.T,(len(classes),*y0.T.shape))
        z = np.linalg.solve(obs,rhs).transpose(2,0,1)
        evidence[rows] = -.5*(ld+(z*y0[:,None]).sum(2))
        forecasts[rows] = np.einsum('nci,ciq->ncq',z,cross[:,mask])
    weights = np.full(len(classes),1./len(classes))
    measured = np.isfinite(y).any(1)
    for _ in range(80):
        weights = 1.+softmax(evidence[measured]+np.log(weights),axis=1).sum(0)
        weights /= weights.sum()
    return np.einsum('nc,ncq->nq',softmax(evidence+np.log(weights),axis=1),forecasts),weights


def priors():
    genes,minutes,_,base = pulse.background()
    folder = pulse.HOME/'2026-12-21-early-1050'
    info = json.loads(pulse.check(folder/'issued.json',EARLY).read_bytes())
    with np.load(pulse.check(folder/'predictions.npz',info['forecast'])) as f:
        ids = f['index']
        np.testing.assert_array_equal(f['genes'],genes[ids])
        np.testing.assert_array_equal(f['minutes'],minutes)
        prior = base[0].copy()
        prior[:,ids] = f['pred'][0,0]
        curve = np.zeros_like(prior)
        curve[:,ids] = f['pred'][8,0]
    return genes,minutes,.65*np.stack([prior,np.zeros_like(prior),base[0],curve])


def training(receiver,genes):
    """Always open only the three or two prespecified source files."""
    folders = old.read(old.model.folder('rna-filter-test')/'spec.json',old.SPEC)['folders']
    panels = []
    for key,pin in [('596',old.historical.RNA),('602',old.historical.LATE)]:
        path = Path(folders[key])
        design,hashes = old.historical.load_design(path,pin)
        for series in sources(receiver):
            if (series==AUX)!=(key=='602'):
                continue
            assert series not in RECEIVERS[receiver]
            names,t,y = old.historical.assay(path,series,design[series],hashes)
            lookup = dict(zip(names,y,strict=True))
            assert len(lookup)==len(names)
            missing = np.full(len(t),np.nan)
            block = np.stack([lookup.get(g,missing) for g in genes])
            block = (block-np.nanmedian(block,0))/(1. if series=='GSE69822' else .6)
            panels.append((series,t,block))
    assert [s for s,*_ in panels]==sources(receiver)
    return (np.hstack([y for _,_,y in panels]),np.concatenate([t for _,t,_ in panels]),
            np.repeat(np.arange(len(panels)),[len(t) for _,t,_ in panels]))


def solve(y,t,groups,minutes,means,q):
    noise = np.clip(np.nanmedian(abs(y),0)/.67449,.07,.65)
    a,b = [np.searchsorted(minutes,x) for x in (t,q)]
    np.testing.assert_array_equal(minutes[a],t)
    np.testing.assert_array_equal(minutes[b],q)
    z,weights = [],[]
    for i in range(7):
        mu = means[i if i<4 else 0]
        use = groups<groups.max() if i==4 else np.ones(len(groups),bool)
        pred,w = infer(y[:,use]-mu[a[use]].T,t[use],groups[use],noise[use],q,
                       correlation=0. if i==5 else .45,classes=[(.3,.8,1.)] if i==6 else CLASSES)
        z.append(pred+mu[b].T)
        weights.append(w)
    z.extend([z[0]*.5,z[0]*1.5])
    dt = abs(np.subtract.outer(np.log(15.+t),np.log(15.+q)))
    valid = np.isfinite(y)
    clean = np.nan_to_num(y)
    smooth = np.exp(-.5*(dt/.55)**2)/noise[:,None]**2
    total = valid@smooth
    avg = np.divide(clean@smooth,total,out=np.zeros_like(total),where=total>0.)
    # For equal distances take the first available observation in source order.
    nearest = np.argmin(np.where(valid[:,:,None],dt,np.inf),axis=1)
    z.extend([avg,.4*avg,np.take_along_axis(clean,nearest,axis=1),
              np.broadcast_to(clean[:,[-1]],avg.shape),np.zeros_like(avg)])
    assert len(z)==len(NAMES) and np.isfinite(z).all()
    return np.stack(z),noise,np.stack(weights[:6])


def issue(root,receiver,pin):
    pulse.lock(root,'issue',pin)
    pulse.check('docs/trajectory1053_plan.md',PLAN)
    genes,minutes,means = priors()
    y,t,g = training(receiver,genes)
    q = np.array([15,40,90,180,300] if receiver=='Kiselev' else [20,30,40,60,120,240])
    forecasts,noise,weights = solve(y,t,g,minutes,means,q)
    target = root/(receiver+'.npz')
    with target.open('xb') as f:
        np.savez_compressed(f,genes=genes,minutes=q,source_times=t,groups=g,noise=noise,
                            weights=weights,models=NAMES,sources=sources(receiver),
                            predictions=forecasts*(1. if receiver=='Kiselev' else .6))
    print(receiver,pulse.digest(target),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]),*sys.argv[2:])

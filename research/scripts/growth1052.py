"""Purged line/date episodes and entropic protection against group-specific risk."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scripts import growth1046 as prev

base = prev.base
OUT = prev.OUT.with_name('2026-12-21-growth-1052')
PLAN = Path('docs/growth1052_plan.md')
PRIOR = '60abdfadebb446bc0ea6d35f29d71be53b508278377bba8d59e9863884e5b4d6'
PINS = dict(issued=PRIOR,**{'original':prev.PINS})
NAMES = [k+'1052' for k in ('mean','pooled','unadjusted','summary','random','no_day',
                              'fixed','unshrunk','larger','robust')]
write = prev.prev.write


def balance(rows):
    by = rows.groupby(['site','pair'])
    within = by.line.transform('size').to_numpy()
    pairs = rows.groupby('site').pair.transform('nunique').to_numpy()
    return .5/within/pairs


def episodes(rows):
    # Both the held line identities and held calendar dates leave the fit.
    line,day = (pd.factorize(rows[k],sort=True)[0]%3 for k in ('line','date'))
    for i in range(3):
        for j in range(3):
            yield np.flatnonzero((line!=i)&(day!=j)),np.flatnonzero((line==i)&(day==j))


def nuisance(x,y,w):
    system = x.T@(w[:,None]*x)
    system.flat[::len(system)+1] += .005
    return np.linalg.solve(system,x.T@(w[:,None]*y))


def residualize(rows,x,y,w):
    out = np.zeros_like(y)
    for a,b in episodes(rows):
        out[b] = y[b]-x[b]@nuisance(x[a],y[a],w[a]/w[a].sum())
    return out


def features(packet):
    """Describe each donor population and its local departures from the mean."""
    query = packet['query']
    design = []
    rng = np.random.default_rng(1052)
    for first in range(0,len(query),512):
        sl = slice(first,first+512)
        ix = packet['indices'][sl]
        donor = packet['donor'][ix]
        valid = ix>=0
        count = valid.sum(2)
        w = valid/count.clip(min=1)[:,:,None]
        ordering = np.where(valid,rng.random(ix.shape),2.).argsort(2)
        distance = np.mean((donor[...,:6]-query[sl,None,None,:6])**2,axis=3)
        score = np.exp(-2.*np.minimum(distance,20.))*valid
        local = score/score.sum(2,keepdims=True).clip(min=1.e-30)-w
        center = donor[...,10]
        grid = donor[...,6:].mean(3)
        central = (center*w).sum(2)
        middle = (grid*w).sum(2)
        spread = np.sqrt((w*(grid-middle[:,:,None])**2).sum(2))
        aligned = np.stack([(local*center).sum(2),(local*grid).sum(2)],2)
        random = np.stack([(local*np.take_along_axis(t,ordering,axis=2)).sum(2)
                           for t in (center,grid)],2)
        common = np.stack([central,middle,(w*np.tanh(grid)).sum(2),
                          (w*np.tanh(center)).sum(2),spread],2)
        z = np.concatenate([common,aligned],2)
        rotated = np.concatenate([common,random],2)
        c = np.column_stack([np.ones(len(ix)),np.tanh(query[sl]),count>0,
                             np.tanh((distance*w).sum(2)),
                             (donor[...,:6].mean(3)*w).sum(2)])
        design.append((c,z,count>0,rotated))
    return tuple(np.concatenate(parts) for parts in zip(*design,strict=True))


def risk(rows,x,target,robust):
    """Penalize excess error relative to making no residual correction."""
    w = balance(rows)
    size = rows.groupby(['site','pair']).line.transform('nunique')
    strata = rows.site.astype(str)+'_'+(size==1).astype(str)
    groups = []
    for key in (rows.site,rows.line,rows.date,strata):
        index = pd.factorize(key)[0]
        groups.append((index,w/np.bincount(index,w)[index]))
    start = np.hypot(target,.15)
    def objective(beta):
        residual = x@beta-target
        scale = np.hypot(residual,.15)
        loss = scale-start
        dw = w
        result = w@loss
        if robust:
            # Divide half the objective equally among four group partitions.
            dw = .5*w
            result *= .5
            for index,a in groups:
                group = np.bincount(index,a*loss)/.04
                normalizer = logsumexp(group)
                result += .125*.04*(normalizer-np.log(len(group)))
                dw += .125*a*np.exp(group-normalizer)[index]
        return result+.02*(beta@beta),x.T@(dw*residual/scale)+.04*beta
    return objective


def solve(rows,x,y,robust):
    fn = risk(rows,x,y,robust)
    fit = minimize(fn,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,
                   options=dict(gtol=1.e-9,ftol=1.e-14,maxiter=500))
    assert np.abs(fit.jac).max()<1.e-6
    print('Fit',x.shape,'robust',robust,'steps',fit.nit,'gradient',np.abs(fit.jac).max())
    return fit.x


def interact(rows,z,spread):
    n = rows.groupby(['site','pair']).line.transform('nunique').to_numpy()
    gate = 1./np.sqrt(n[:,None,None])
    return np.stack([z,z*gate,z*np.tanh(spread[:,:,None])],1).reshape(len(rows),-1)


def packet(site,phase):
    pin = Path('results/growth1046_issued.json')
    assert base.digest(pin)==PRIOR
    path = prev.OUT/'issued'/(site+('_development' if phase=='development' else '')+'.npz')
    assert base.digest(path)==json.loads(pin.read_text())['files'][path.name]
    with np.load(path) as z:
        return {k:z[k] for k in z.files}


def issue():
    assert __debug__ and PLAN.exists()
    folder = OUT/'issued'
    folder.mkdir()
    panels = list(prev.prev.calibration())
    rows = pd.concat([r for _,r,_,_ in panels],ignore_index=True)
    y = np.concatenate([e for _,_,_,e in panels])/10.
    batches = []
    for site,r,_,_ in panels:
        h = packet(site,'development')
        np.testing.assert_array_equal(h['ids'],r.center)
        batches.append(features(h))
        print(site,len(r),'development')
    c,z,present,_ = (np.concatenate(items) for items in zip(*batches,strict=True))
    response = np.column_stack([y.clip(-3.,3.),z.reshape(len(y),-1)])
    weights = balance(rows)
    residual = residualize(rows,c,response,weights)
    deconf = residual[:,1:].reshape(z.shape)*present[:,:,None]
    x = interact(rows,deconf,z[:,:,4])
    beta = dict(main=solve(rows,x,residual[:,0],True),
                mean=solve(rows,x,residual[:,0],False),
                pooled=solve(rows,x[:,:35],residual[:,0],True),
                unadjusted=solve(rows,interact(rows,z,z[:,:,4]),response[:,0],True))
    coeff = nuisance(c,response,weights)
    np.savez(folder/'fit.npz',ids=rows.center.to_numpy(),residual=residual,coeff=coeff,**beta)
    details = {}
    for site,_,r,_ in panels:
        a = packet(site,'held')
        np.testing.assert_array_equal(a['ids'],r.center)
        assert a['names'].tolist()==prev.NAMES
        query,features_out,visible,permuted = features(a)
        expected = (query@coeff[:,1:]).reshape(features_out.shape)
        def expand(u):
            return interact(r,u,features_out[:,:,4])
        d = (features_out-expected)*visible[:,:,None]
        x = expand(d)
        nominal = x@beta['main']
        summarized = d.copy()
        summarized[:,:,5:] = 0.
        off_day = d.copy()
        off_day[:,[0,2,4]] = 0.
        random = expand((permuted-expected)*visible[:,:,None])
        fixed = d[:,:,1].sum(1)/visible.sum(1).clip(min=1)
        p = a['values']
        start = p[:,-1]
        # All residual fits use ten-point units. The nominal update retains 60%.
        delta = np.column_stack([x@beta['mean'],x[:,:35]@beta['pooled'],
             expand(features_out)@beta['unadjusted'],expand(summarized)@beta['main'],
             random@beta['main'],expand(off_day)@beta['main'],.15*fixed])
        values = np.column_stack([start[:,None]+6.*delta,
            p[:,0]+(start-p[:,0])/.35,start+10.*nominal,start+6.*nominal])
        assert values.shape==(len(r),10) and np.isfinite(values).all()
        np.savez(folder/(site+'.npz'),ids=a['ids'],values=values,names=NAMES)
        details[site] = dict(mean_abs_shift=float(np.mean(abs(6.*nominal))),n=len(r))
        print(site,details[site])
    files = {f.name:base.digest(f) for f in folder.glob('*.npz')}
    write(folder/'issued.json',dict(study=1052,plan=base.digest(PLAN),inputs=PINS,
            lock=base.digest(OUT/'frozen.sha256'),files=files,names=NAMES,sites=details))


if __name__=='__main__':
    issue()

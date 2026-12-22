"""945. Conditional median of transported historical forecast errors."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize

from scripts import systems_citrate_transport as prior
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

sets,base = prior.sets,prior.base
PLAN = 'c138b24667fb832a21617d978e49843d05a44611577106178af65950a1a1e2b4'
PROTO = 'docs/systems_citrate_anchor_plan.md'
CODE = ('scripts/systems_citrate_anchor.py','scripts/systems_citrate_anchor_score.py',
        'tests/test_systems_citrate_anchor.py',*prior.CODE)
MODES = ('raw','in_sample','mean','no_atom','equal','within','between','full')
NAMES = ['anchor945/'+s for s in MODES[:-1]]+['anchor945']


def between(x,d,m):
    """Average within each person, preserving the original specimen order."""
    out = np.empty_like(x)
    for donor in np.unique(d):
        mask = d==donor
        out[mask] = np.average(x[mask],weights=m[mask],axis=0)
    return out


def transfer(x,r,w,d,exclude):
    """Leave a donor out of the slope used to transfer their historical errors."""
    n = len(d)
    changes = np.empty((len(x)-n,n,r.shape[1]))
    for person in (np.unique(d) if exclude else [None]):
        source = (d==person) if exclude else np.ones(n,bool)
        fit = ~source if exclude else source
        weights = w[fit]/w[fit].sum()
        z = x[:n][fit]
        z = z-weights@z
        y = r[fit]-weights@r[fit]
        gram = (z.T*weights)@z
        penalty = max(1.e-12,.25*np.trace(gram))
        coef = np.linalg.solve(gram+penalty*np.eye(x.shape[1]),(z.T*weights)@y)
        shifts = (x[n:,None]-x[:n][None,source])@coef
        changes[:,source] = r[source]+shifts
    return changes


def median(start,examples,weights,scale):
    """Solve in units of one training residual RMS, with explicit sum and lower constraints."""
    lo = -start/scale
    scaled = examples/scale
    def objective(change):
        diff = change-scaled
        length = np.hypot(diff,.1)
        return weights@length.sum(1),weights@(diff/length)
    total = {'type':'eq','fun':np.sum,'jac':np.ones_like}
    solution = minimize(objective,np.zeros(6),jac=True,method='SLSQP',
                        bounds=[(z,None) for z in lo],constraints=total,
                        options=dict(ftol=1.e-13,maxiter=300))
    p = start+solution.x*scale
    g = objective(solution.x)[1]
    gap = abs(p-base.project((p-scale*g)[None])[0]).max()/scale
    require(gap<1.e-5 and abs(p.sum()-1.)<1.e-10 and p.min()>-1.e-10,'Invalid median')
    return base.project(p[None])[0],gap


def fit(held,d,nested,outer,y):
    train = ~held
    require(held.dtype==bool and np.unique(d[held]).size==1 and
            not np.intersect1d(d[held],d[train]).size and np.isnan(nested[held]).all() and
            np.isnan(y[held]).all() and np.isfinite(y[train]).all(),'Invalid held fold')
    order = np.r_[np.flatnonzero(train),np.flatnonzero(held)]
    bank = np.concatenate([nested[train],outer[held]])
    mass = bank[:,0].sum(1)
    n = train.sum()
    require(mass.min()>0 and bank.min()>=0 and np.isfinite(bank).all(),'Invalid bank')
    np.testing.assert_allclose(bank.sum(2),np.tile(mass[:,None],(1,6)),rtol=0.,atol=1.e-10)
    np.testing.assert_allclose(y[train].sum(1),mass[:n],atol=1.e-10,rtol=0.)
    people,index,count = np.unique(d[train],return_inverse=True,return_counts=True)
    uniform = 1./(count[index]*len(people))
    w = uniform*mass[:n]
    w /= w.sum()
    atom = 1./(1+len(people))
    weights = np.r_[w*(1.-atom),atom]
    choice = base.choice(bank[:n],d[train],y[train])
    shares = bank/mass[:,None,None]
    x = (shares-shares.mean(1,keepdims=True)).reshape(len(d),-1)
    centers = between(x,d[order],mass)
    selected = np.einsum('ijk,j->ik',shares,choice)
    main = transfer(x,y[train]/mass[:n,None]-selected[:n],w,d[train],True)
    forecasts,gradient = [],0.
    for mode in MODES:
        start = shares.mean(1) if mode=='equal' else selected
        residual = y[train]/mass[:n,None]-start[:n]
        scale = max(1.e-6,np.sqrt(uniform@(residual**2).mean(1)))
        if mode=='raw':
            examples = np.broadcast_to(residual,(held.sum(),n,6))
        elif mode in ('mean','no_atom','full'):
            examples = main
        else:
            features = {'within':x-centers,'between':centers}.get(mode,x)
            examples = transfer(features,residual,w,d[train],mode!='in_sample')
        pred = []
        for center,values in zip(start[n:],examples,strict=True):
            if mode=='mean':
                estimate = base.project((center+(1.-atom)*w@values)[None])[0]
            else:
                extra = mode!='no_atom'
                batch = np.vstack([values,np.zeros(6)]) if extra else values
                estimate,gap = median(center,batch,weights if extra else w,scale)
                gradient = max(gradient,gap)
            pred.append(estimate)
        forecasts.append(pred)
    return np.stack(forecasts)*mass[n:,None],gradient


def panel(root,site,latest,prev):
    d,y,rows,_ = sets.aligned(root,site,latest)
    previous = root.parent/'2026-12-18-citrate-512'
    token = sets.record(previous/'issued.json','aebad2448d5744929c59cbd5189b557af6a0e560bad75e5b0b75a53a1cfe3d50')
    source = token['sites'][site]
    roster = latest['roster']
    require(source['roster']==roster==prev['roster'],'Wrong panel')
    with np.load(sets.checked(previous/(site+'_pred.npz'),source['pred'])) as f:
        np.testing.assert_array_equal(rows,f['rows'])
        nested,outer = f['training'],f['outer']
    gaps = []
    pred = np.full((len(NAMES),len(d),6),np.nan)
    for i,person in enumerate(np.unique(d)):
        held = d==person
        masked = y.copy()
        masked[held] = np.nan
        pred[:,held],gap = fit(held,d,nested[i],outer,masked)
        gaps.append(gap)
    require(len(gaps)==latest['donors'] and pred.min()>=0 and
            abs(pred.sum(2)-outer[:,0].sum(1)).max()<1.e-12,'Invalid conditional profiles')
    file = root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=pred,rows=rows,roster=roster)
    return dict(file=digest(file),roster=roster,donors=len(gaps),rows=len(d),gradient=max(gaps))


def issue(root):
    code = {k:digest(REPO/k) for k in CODE}
    require(__debug__ and digest(REPO/PROTO)==PLAN and
            {line[66:]:line[:64] for line in (root/'program.sha256').read_text().splitlines()}==
            {**code,PROTO:PLAN},'Invalid program')
    earlier = sets.record(root.parent/sets.FOLDER/'issued.json',sets.PREV)
    prev = sets.record(root.parent/'2026-12-19-systems-citrate-subsets'/'issued.json',prior.pools.PARENT)
    sites = {}
    for site in SITES:
        sites[site] = panel(root,site,earlier['sites'][site],prev['sites'][site])
        print(site,sites[site]['gradient'],flush=True)
    path = root/'issued.json'
    with path.open('x') as out:
        json.dump(dict(plan=PLAN,code=code,study=945,previous=prior.pools.PARENT,methods=NAMES,sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())

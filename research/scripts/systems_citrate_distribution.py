"""923. Distributions of citrate shares from whole-donor regression errors."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.linalg import solve
from scripts import systems_citrate_reference_test as prior
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

sets,base = prior.model.sets,prior.model.base
PLAN = 'fefd4b66a5f11e03932e6dc2c87af626ca21f1fb2ed51b7fdb145d034372cf1b'
PROTO = 'docs/systems_citrate_distribution_plan.md'
CODE = ('scripts/systems_citrate_distribution.py','scripts/systems_citrate_distribution_score.py',
        'tests/test_systems_citrate_distribution.py',*prior.CODE)
MODES = ('center','in_sample','additive','mean','uniform','projected','no543','full')
NAMES = ['distribution923/'+s for s in MODES[:-1]]+['distribution923']


def move(u,truth,v):
    """Move log-map errors from source roots u to a fixed receiving root v."""
    tangent = truth-(u*truth).sum(1,keepdims=True)*u
    length = np.linalg.norm(tangent,axis=1)
    angle = np.arctan2(length,(u*truth).sum(1))
    tangent -= ((tangent@v)/(1.+u@v))[:,None]*(u+v)
    scale = np.divide(np.sin(angle),length,out=np.ones_like(angle),where=length>0.)
    cloud = (v*np.cos(angle)[:,None]+scale[:,None]*tangent)**2
    np.testing.assert_allclose(cloud.sum(1),1.,atol=2.e-12,rtol=0.)
    return cloud


def decision(cloud,weight,projected=False):
    """Minimize weighted absolute errors by allocating mass to cheapest intervals."""
    order = np.argsort(cloud,axis=0)
    knots = np.take_along_axis(cloud,order,axis=0)
    cumulative = np.cumsum(np.asarray(weight)[order],axis=0)
    if projected:
        medians = knots[(cumulative>=.5).argmax(0),np.arange(6)]
        return base.project(medians[None])[0]
    # The slope of the expected loss changes by twice each atom's weight.
    cost = np.round(np.vstack((np.zeros(6),cumulative)),12)
    lengths = np.diff(np.vstack((np.zeros(6),knots,np.ones(6))),axis=0).clip(0)
    ix = np.argsort(cost,axis=None)
    stop = np.searchsorted(np.cumsum(lengths.ravel()[ix]),1.)
    cutoff = cost.ravel()[ix[stop]]
    taken = (lengths*(cost<cutoff)).sum(0)
    tied = (lengths*(cost==cutoff)).sum(0)
    return taken+np.clip((1.-taken.sum())/tied.sum(),0.,1.)*tied


def ridge(z,response,w,donors):
    """Apply the block deletion formula to the last ridge fit only."""
    a = z[:len(w)]
    kernel = z@a.T
    system = kernel[:len(w)]+np.diag(.04/w)
    inverse = solve(system,np.eye(len(w)),assume_a='pos')
    coef = inverse@response
    deleted = np.empty_like(response)
    for donor in np.unique(donors):
        rows = np.flatnonzero(donors==donor)
        deleted[rows] = response[rows]-np.linalg.solve(inverse[np.ix_(rows,rows)],coef[rows])
    return kernel@coef,deleted


def normalize(baseline,correction):
    root = np.sqrt(baseline)
    moved = np.maximum(root+correction,0.)
    norm = np.linalg.norm(moved,axis=1,keepdims=True)
    return np.divide(moved,norm,out=root,where=norm>0.)


def predict(start,truth,z,w,donors,uniform):
    n = len(w)
    response = truth-np.sqrt(start[:n])
    whole,deleted = ridge(z,response,w,donors)
    center = normalize(start,whole)
    u = normalize(start[:n],deleted)
    predictions = []
    for v,row in zip(center[n:],z[n:],strict=True):
        log_weight = -.5*np.sum((z[:n]-row)**2,axis=1)
        p = uniform*np.exp(log_weight-log_weight.max())
        p /= p.sum()
        cloud = move(u,truth,v)
        additive = base.project(v*v+truth*truth-u*u)
        predictions.append([v*v,decision(move(center[:n],truth,v),p),decision(additive,p),
                            p@cloud,decision(cloud,uniform),decision(cloud,p,True),decision(cloud,p)])
    return np.array(predictions).transpose(1,0,2)


def fit(held,d,nested,outer,y,visible):
    train = ~held
    require(held.dtype==bool and np.unique(d[held]).size==1 and
            not np.intersect1d(d[held],d[train]).size and np.isnan(nested[held]).all() and
            np.isnan(y[held]).all() and np.isfinite(y[train]).all(),'Invalid held fold')
    bank = np.where(held[:,None,None],outer,nested)
    m = bank[:,0].sum(1)
    require(m.min()>0 and bank.min()>=0 and np.isfinite(bank).all(),'Invalid bank')
    np.testing.assert_allclose(bank.sum(2),np.tile(m[:,None],(1,6)),rtol=0.,atol=1.e-10)
    np.testing.assert_allclose(y[train].sum(1),m[train],atol=1.e-10,rtol=0.)
    _,index,count = np.unique(d[train],return_inverse=True,return_counts=True)
    uniform = 1./(count[index]*len(count))
    w = uniform*m[train]
    w /= w.sum()
    anchor = base.choice(bank[train],d[train],y[train])
    profiles = bank/m[:,None,None]
    start = np.einsum('ijk,j->ik',profiles,anchor)
    r = y[train]/m[train,None]-start[train]
    # Reproduce 543 without using the held donor's tumor outcomes.
    unit = max(1.e-6,np.sqrt(uniform@(r*r).mean(1)))
    delta = profiles-profiles.mean(1,keepdims=True)
    norm = max(1.e-6,np.sqrt(uniform@(delta[train]**2).sum((1,2))))
    design = base.design(np.column_stack([delta.reshape(len(y),-1)/norm,np.full(len(y),.5)]),'diagonal')
    coef,gradient,_ = base.solve_fit(design[train],r/unit,w,.25,False,False)
    corrected = base.project(start+unit*(design@coef))
    # Place training rows first so the kernel's leading square block is the fit.
    order = np.r_[np.flatnonzero(train),np.flatnonzero(held)]
    x = np.column_stack([visible,profiles.reshape(len(d),-1),start])
    mu = w@x[train]
    std = np.sqrt(w@((x[train]-mu)**2)).clip(1.e-6)
    z = np.clip((x[order]-mu)/std,-5.,5.)/np.sqrt(x.shape[1])
    z = np.column_stack([z,np.ones(len(d))])
    args = (np.sqrt(y[train]/m[train,None]),z,w,d[train],uniform)
    estimates = predict(corrected[order],*args)
    basic = predict(start[order],*args)[-1:]
    result = np.concatenate([estimates[:-1],basic,estimates[-1:]])
    return result*m[held,None],m[held,None]*corrected[held],gradient


def panel(root,site,latest,prev):
    d,y,rows,designs = sets.aligned(root,site,latest)
    full = designs[tuple(prev['measurements'])]
    widths = [v[1] for v in sets.model.LAYOUT[site].values()]
    # Only raw, paired raw differences and the six companion means.
    nraw = 31+sum(widths)
    ncol = nraw+sum(w-1 for w in widths)
    visible = np.column_stack([full[:,:nraw],full[:,ncol:ncol+nraw],full[:,2*ncol:2*ncol+6]])
    previous = root.parent/'2026-12-18-citrate-512'
    record512 = sets.record(previous/'issued.json','aebad2448d5744929c59cbd5189b557af6a0e560bad75e5b0b75a53a1cfe3d50')
    record512 = record512['sites'][site]
    roster = latest['roster']
    require(record512['roster']==roster==prev['roster'],'Wrong panel')
    with np.load(sets.checked(previous/(site+'_pred.npz'),record512['pred'])) as f:
        np.testing.assert_array_equal(rows,f['rows'])
        nested,outer = f['training'],f['outer']
    parent = root.parent/'2026-12-18-citrate-543'
    receipt = sets.record(parent/'issued.json','fadc85f13c593a50a69d874c3f221f32403fbd817b408a06e51f1c3120d23c88')
    with np.load(sets.checked(parent/(site+'_pred.npz'),receipt['sites'][site]['pred'])) as f:
        np.testing.assert_array_equal(rows,f['rows'])
        anchor = f['pred'][f['names'].tolist().index('redistribute/diagonal')]
    series = []
    prediction = np.full((len(NAMES),len(d),6),np.nan)
    for i,person in enumerate(np.unique(d)):
        held = d==person
        masked = y.copy()
        masked[held] = np.nan
        prediction[:,held],check,gradient = fit(held,d,nested[i],outer,masked,visible)
        series.append((gradient,abs(check-anchor[held]).max()))
    gradient,delta = np.max(series,axis=0)
    require(delta<1.e-11 and len(series)==latest['donors'] and prediction.min()>=0 and
            abs(prediction.sum(2)-anchor.sum(1)).max()<1.e-12,'Invalid conditional profiles')
    file = root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=prediction,rows=rows,roster=roster)
    return dict(file=digest(file),roster=roster,donors=len(series),rows=len(d),
                gradient=gradient,old_gap=delta)


def issue(root):
    code = {k:digest(REPO/k) for k in CODE}
    require(__debug__ and digest(REPO/PROTO)==PLAN and
            {line[66:]:line[:64] for line in (root/'program.sha256').read_text().splitlines()}==
            {**code,PROTO:PLAN},'Invalid program')
    earlier = sets.record(root.parent/sets.FOLDER/'issued.json',sets.PREV)
    prev = sets.record(root.parent/'2026-12-19-systems-citrate-subsets'/'issued.json',prior.model.PARENT)
    sites = {}
    for site in SITES:
        sites[site] = panel(root,site,earlier['sites'][site],prev['sites'][site])
        print(site,sites[site]['old_gap'],flush=True)
    path = root/'issued.json'
    with path.open('x') as out:
        json.dump(dict(plan=PLAN,code=code,study=923,previous=prior.model.PARENT,methods=NAMES,sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())

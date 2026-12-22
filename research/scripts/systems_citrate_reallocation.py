"""1018. Balance training examples and estimate all six shares jointly for each tumor."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.linalg import solve
from scipy.special import logsumexp, softmax

from scripts import systems_citrate_innovations as prior
from scripts.systems_citrate_kriging import unpack
from scripts.systems_citrate_joint_parent import digest, require, REPO, SITES

sets,pools = prior.sets,prior.pools
PLAN = '64b6c5e189ac4f35b35f3a69ab924b2a8a875ba60e8ec4a8e0bfffca1770053a'
PROTO = 'docs/systems_citrate_reallocation_plan.md'
CODE = ('scripts/systems_citrate_reallocation.py','scripts/systems_citrate_reallocation_score.py',
        'tests/test_systems_citrate_reallocation.py',*prior.CODE)
MODES = ('unbalanced','pooled','mean','displaced','equal_scale','in_sample','no_deviation','full')
NAMES = ['reallocation1018/'+k for k in MODES[:-1]]+['reallocation1018']


def balance(X,q,u):
    """Solve the entropy-regularized moment matching dual by damped Newton steps."""
    delta = X-q
    logu = np.log(u)
    penalty = .20
    a = np.zeros(len(q))
    def loss(z):
        return logsumexp(logu+delta@z)+.5*penalty*(z@z)
    for _ in range(60):
        w = softmax(logu+delta@a)
        center = w@delta
        grad = center+penalty*a
        if abs(grad).max()<1.e-10:
            return w
        residual = delta-center
        curvature = residual.T@(w[:,None]*residual)+penalty*np.eye(len(a))
        step = solve(curvature,grad,assume_a='pos')
        rate = 1.
        while loss(a-rate*step)>loss(a)-1.e-4*rate*(grad@step)+1.e-14:
            rate *= .5
            require(rate>1.e-12,'No balance descent')
        a -= rate*step
    raise ArithmeticError('Uncertified balance')


def allocate(anchor,examples,b,w,mean):
    """Invert the six marginal cost curves at a common slope, respecting zero shares."""
    if mean:
        def change(slope):
            return np.maximum(-anchor,(b*slope+w@examples)/1.5)
    else:
        z = examples/b
        # Derivative knots in units of b. Include both feasible boundaries.
        edges = np.sort(np.vstack([-anchor/b,(1.-anchor)/b,z-.25,z+.25]),axis=0)
        values = .5*edges+np.einsum('t,etj->ej',w,
                                    np.clip(4.*(edges[:,None]-z),-1.,1.))
        def change(slope):
            return np.maximum(-anchor,b*np.array([np.interp(slope,c,x)
                for c,x in zip(values.T,edges.T,strict=True)]))
    # A slope of +/-1 brackets the zero-sum change for the absolute loss.
    bound = max(1.,np.max(abs((w@examples)/b))) if mean else 1.
    left,right = -bound,bound
    for _ in range(62):
        mid = (left+right)*.5
        if change(mid).sum()>0:
            right = mid
        else:
            left = mid
    x = change((left+right)*.5)
    require(abs(x.sum())<1.e-12 and min(anchor+x)>=-1.e-12,'Invalid allocation')
    return x


def deleted(d,bank,y):
    """Omit a second person from 512 selection and 543 fitting on a fixed inner bank."""
    estimates = np.empty_like(y)
    for person in np.unique(d):
        omit = d==person
        train = bank.copy()
        train[omit] = np.nan
        masked = y.copy()
        masked[omit] = np.nan
        anchor,_,_ = prior.anchor(d,omit,train,bank,masked)
        estimates[omit] = anchor[omit]
    return estimates


def visible(x,mass):
    pieces = []
    n = len(mass)
    for z in x['companions']:
        size = z[:,1:].sum(1)+.02
        f = np.column_stack([np.sqrt(z),.35*np.sqrt(z[:,1:]/size[:,None]),.18*np.log(size)])
        pieces.extend([f[:n],f[:n]-f[n:][x['key']]])
    return np.column_stack([*pieces,np.sqrt(x['known'][x['key']]),.18*np.log(mass+.02)])


def fit(d,held,nested,outer,y,inputs):
    A,mass,_ = prior.anchor(d,held,nested,outer,y)
    train = ~held
    prior_A = deleted(d[train],nested[train],y[train])
    truth = y[train]/mass[train,None]
    shares = np.where(held[:,None,None],outer,nested)/mass[:,None,None]
    same = np.equal.outer(d,d)
    u = mass[train]/same.sum(1)[train]
    u /= u.sum()
    def standardized(X):
        z = X-u@X[train]
        z /= max(1.e-4,np.sqrt(u@(z[train]**2).sum(1)))
        return z/np.maximum(1.,np.linalg.norm(z,axis=1,keepdims=True)/3.)
    within = inputs-(same@(mass[:,None]*inputs))/(same@mass)[:,None]
    disagreement = (shares-shares.mean(1,keepdims=True)).reshape(len(d),-1)
    reduced = np.column_stack([standardized(inputs),standardized(disagreement)])/np.sqrt(3.)
    F = np.column_stack([reduced,standardized(within)/np.sqrt(3.)])
    var = shares.var(1)
    scale = np.sqrt(var+u@var[train]+.005**2)
    changes = np.zeros((len(MODES),held.sum(),6))
    posterior = []
    for j,k in enumerate(np.flatnonzero(held)):
        w = balance(F[train],F[k],u)
        shifted = balance(np.roll(F[train],1,axis=0),F[k],u)
        between = balance(reduced[train],reduced[k],u)
        posterior.append([w,shifted,between])
        for h,mode in enumerate(MODES):
            if mode=='pooled':
                continue
            weight = dict(unbalanced=u,displaced=shifted,no_deviation=between).get(mode,w)
            samples = truth-(A[train] if mode=='in_sample' else prior_A)
            if mode!='equal_scale':
                samples *= scale[k]/scale[train]
            b = np.maximum(.001,u@abs(samples))
            changes[h,j] = allocate(A[k],samples,b,weight,mode=='mean')
    avg = np.average(changes[-1],axis=0,weights=mass[held])
    changes[1] = prior.restrict(A[held],avg,np.ones(6,bool))
    out = mass[held,None]*np.maximum(0.,A[held]+changes)
    return out,changes,np.stack(posterior,axis=1),prior_A,mass[held,None]*A[held]


def panel(root,site,latest,prev):
    d,y,rows,designs = sets.aligned(root,site,latest)
    full = designs[tuple(prev['measurements'])]
    widths = [v[1] for v in sets.model.LAYOUT[site].values()]
    x = unpack(d,full,widths)
    roster = latest['roster']
    def archived(study,pin):
        folder = root.parent/('2026-12-18-citrate-'+study)
        receipt = sets.record(folder/'issued.json',pin)['sites'][site]
        require(receipt['roster']==roster==prev['roster'],'Roster mismatch')
        return np.load(sets.checked(folder/(site+'_pred.npz'),receipt['pred']))
    with archived('512','aebad2448d5744929c59cbd5189b557af6a0e560bad75e5b0b75a53a1cfe3d50') as f:
        np.testing.assert_array_equal(rows,f['rows'])
        nested,outer = f['training'],f['outer']
    with archived('543','fadc85f13c593a50a69d874c3f221f32403fbd817b408a06e51f1c3120d23c88') as f:
        np.testing.assert_array_equal(rows,f['rows'])
        old = f['pred'][f['names'].tolist().index('redistribute/diagonal')]
    inputs = visible(x,1.-x['raw'][:len(d),9])
    pred = np.full((len(MODES),len(d),6),np.nan)
    changes = np.full_like(pred,np.nan)
    baseline = np.full_like(old,np.nan)
    weights = np.zeros((3,len(d),len(d)))
    deleted_A = np.full((len(nested),len(d),6),np.nan)
    for i,person in enumerate(np.unique(d)):
        held = d==person
        masked = y.copy()
        masked[held] = np.nan
        out,edit,w,prior_A,check = fit(d,held,nested[i],outer,masked,inputs)
        pred[:,held],changes[:,held],baseline[held] = out,edit,check
        weights[:,held[:,None]&~held] = w.reshape(3,-1)
        deleted_A[i,~held] = prior_A
    gap = abs(baseline-old).max()
    require(gap<1.e-11 and pred.min()>=0 and abs(pred.sum(2)-old.sum(1)).max()<1.e-12,
            'Invalid reconstructed spectra')
    file = root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=pred,rows=rows,roster=roster,changes=changes,
                 weights=weights,deleted=deleted_A)
    return dict(file=digest(file),roster=roster,donors=len(nested),rows=len(d),old_gap=gap,
                deleted=len(nested)*(len(nested)-1))


def issue(root):
    code = {k:digest(REPO/k) for k in CODE}
    require(__debug__ and digest(REPO/PROTO)==PLAN and
            {line[66:]:line[:64] for line in (root/'program.sha256').read_text().splitlines()}==
            {**code,PROTO:PLAN},'Invalid program')
    earlier = sets.record(root.parent/sets.FOLDER/'issued.json',sets.PREV)
    prev = sets.record(root.parent/'2026-12-19-systems-citrate-subsets'/'issued.json',pools.PARENT)
    sites = {}
    for site in SITES:
        sites[site] = panel(root,site,earlier['sites'][site],prev['sites'][site])
        print(site,sites[site]['old_gap'],flush=True)
    path = root/'issued.json'
    with path.open('x') as out:
        json.dump(dict(plan=PLAN,code=code,study=1018,previous=pools.PARENT,
                       methods=NAMES,sites=sites),out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())

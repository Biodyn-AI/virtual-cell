"""939. Recurrent label-count profiles and limited transport from the 543 prediction."""
import json
from math import comb
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize

from scripts import systems_citrate_context as prior
from scripts import systems_citrate_pools as pools
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

sets,base = prior.sets,prior.base
PLAN = '5c2843c66b93a98df93ccc703fb269607511222382105b022b3b283e64813c85'
PROTO = 'docs/systems_citrate_transport_plan.md'
CODE = ('scripts/systems_citrate_transport.py','scripts/systems_citrate_transport_score.py',
        'tests/test_systems_citrate_transport.py',*prior.CODE)
MODES = ('open','once','uniform','no_pair','no_product','common','direct','full')
PHYSICAL = ('open','once','uniform','no_product','full')
NAMES = ['transport939/'+s for s in MODES[:-1]]+['transport939']


def return_table(random_loss):
    """Probability of each returning count conditional on the two incoming counts."""
    out = np.zeros((5,3,5))
    for b in range(5):
        for a in range(3):
            size,labeled,fixed = (6,b+a,0) if random_loss else (4,b,a)
            for remaining in range(size-1):
                out[b,a,remaining+fixed] = (comb(labeled,remaining)*
                    comb(size-labeled,size-2-remaining)/comb(size,2))
    return out


def solve(b,shape,zero,mode):
    """The measured zero fraction fixes the remaining two-carbon probability."""
    require(mode in PHYSICAL and b.shape==(len(zero),5) and shape.shape==(len(zero),2)
            and b.min()>=0 and shape.min()>=0 and zero.min()>=0 and zero.max()<1
            and np.all(b[:,0]>=zero-1.e-12),'Invalid reset state')
    np.testing.assert_allclose(b.sum(1),1.,atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(shape.sum(1),1.,atol=1.e-12,rtol=0.)
    mapping = return_table(mode=='uniform')
    def law(t):
        a = np.column_stack([1.-t,t[:,None]*shape])
        transition = np.einsum('bac,na->ncb',mapping,a)
        if mode=='open':
            f = b
        elif mode=='once':
            f = .5*(b+np.einsum('nij,nj->ni',transition,b))
        else:
            f = np.linalg.solve(2*np.eye(5)-transition,b[:,:,None])[:,:,0]
            np.testing.assert_allclose(2*f,b+np.einsum('nij,nj->ni',transition,f),atol=1.e-13,rtol=0.)
        return a,f
    low,high = np.zeros(len(b)),np.ones(len(b))
    for _ in range(53):
        t = .5*(low+high)
        a,f = law(t)
        increase = f[:,0]*a[:,0]>zero
        low = np.where(increase,t,low)
        high = np.where(increase,high,t)
    spectrum = np.zeros((len(b),7))
    for j in range(3):
        spectrum[:,j:j+5] += f*a[:,j,None]
    np.testing.assert_allclose(spectrum[:,0],zero,atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(spectrum.sum(1),1.,atol=1.e-12,rtol=0.)
    require(spectrum.min()>=-1.e-13,'Negative recurrent mass')
    heavy = np.maximum(0.,spectrum[:,1:])
    return heavy/heavy.sum(1,keepdims=True),t,f


def contexts(full,widths,ncol):
    raw = full[:,:ncol]
    paired = raw-full[:,ncol:2*ncol]
    require(paired.min()>=-1.e-12 and paired.max()<=1.+1.e-12,'Invalid companion tissue')
    visible = np.vstack([raw,paired.clip(0.,1.)])
    known = full[:,2*ncol:2*ncol+6]
    mass = known.sum(1,keepdims=True)
    np.testing.assert_allclose(1.-paired[:,9:10],mass,atol=1.e-10,rtol=0.)
    require(mass.min()>0.,'Unlabeled reference')
    joint,g = pools.profiles(visible,widths,True)
    baseline = joint.sum(2)
    a = joint.sum(1)[:,1:]
    shape = np.divide(a,a.sum(1,keepdims=True),out=np.tile([0.,1.],(len(a),1)),
                      where=a.sum(1,keepdims=True)>0.)
    # Lose one uniformly chosen position from the measured five-carbon proxy.
    index = np.arange(5)/5
    survivor = g[:,:5]*(1.-index)+g[:,1:]*(index+.2)
    amount = survivor[:,1:].sum(1,keepdims=True)
    alpha = .25/(.02+amount)
    adjusted = baseline.copy()
    adjusted[:,1:] += alpha*((1.-baseline[:,:1])*survivor[:,1:]-amount*baseline[:,1:])
    output,roots = {},[]
    for mode in PHYSICAL:
        reset = baseline if mode=='no_product' else adjusted
        shares,t,_ = solve(reset,shape,visible[:,9],mode)
        tumor,reference = np.split(shares,2)
        corrected = base.project(tumor+(known-mass*reference)/(.02+mass))
        output[mode] = tumor,corrected
        roots.append(t.reshape(2,-1))
    return output,np.asarray(roots)


def movements(anchor,tumor,paired):
    """Partition a monotone transport plan by signed distance, reserving two half budgets."""
    x = np.pad(anchor.cumsum(1),((0,0),(1,0)))
    changes = np.zeros((len(anchor),6,12))
    for arm,q in enumerate([tumor,paired]):
        y = np.pad(q.cumsum(1),((0,0),(1,0)))
        overlap = np.minimum(x[:,1:,None],y[:,None,1:])-np.maximum(x[:,:-1,None],y[:,None,:-1])
        for i,j in zip(*np.where(~np.eye(6,dtype=bool)),strict=True):
            group = arm*6+3*int(j>i)+min(3,abs(i-j))-1
            move = .5*np.maximum(0.,overlap[:,i,j])
            changes[:,i,group] -= move
            changes[:,j,group] += move
    np.testing.assert_allclose(anchor+changes.sum(2),.5*(tumor+paired),atol=1.e-12,rtol=0.)
    return changes


def accept(x,y,w):
    """Optimize accepted mass fractions and certify against the unit-box condition."""
    def value(b):
        err = x@b-y
        cost = np.hypot(err,.1)
        grad = np.einsum('n,njk,nj->k',w,x,err/cost)+b
        return float(w@cost.sum(1)+.5*b@b),grad
    n = x.shape[2]
    fit = minimize(value,np.zeros(n),method='L-BFGS-B',jac=True,bounds=[(0.,1.)]*n,
                   options=dict(gtol=1.e-10,ftol=1.e-15,maxiter=600,maxls=60))
    b = fit.x
    gap = abs(b-np.clip(b-value(b)[1],0.,1.)).max()
    require(gap<1.e-6 and b.min()>=0 and b.max()<=1,'Unverified transport optimization')
    return b,float(gap)


def fit(held,d,nested,outer,y,context):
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
    residual = y[train]/m[train,None]-corrected[train]
    scale = max(1.e-6,np.sqrt(uniform@(residual**2).mean(1)))
    predictions,weights = [],[]
    for mode in MODES:
        tumor,paired = context.get(mode,context['full'])
        if mode=='direct':
            predictions.append(tumor[held])
            continue
        x = movements(corrected,tumor,tumor if mode=='no_pair' else paired)
        design = x.sum(2,keepdims=True) if mode=='common' else x
        b,gap = accept(design[train]/scale,residual/scale,w)
        gradient = max(gradient,gap)
        weights.append(np.broadcast_to(b,(12,)))
        forecast = corrected[held]+design[held]@b
        require(forecast.min()>=-1.e-12,'Transport spent more mass than available')
        predictions.append(np.maximum(0.,forecast))
    return np.stack(predictions)*m[held,None],m[held,None]*corrected[held],np.stack(weights),gradient


def panel(root,site,latest,prev):
    d,y,rows,designs = sets.aligned(root,site,latest)
    full = designs[tuple(prev['measurements'])]
    widths = [v[1] for v in sets.model.LAYOUT[site].values()]
    context,roots = contexts(full,widths,31+sum(2*w-1 for w in widths))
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
    series,accepted = [],[]
    prediction = np.full((len(NAMES),len(d),6),np.nan)
    for i,person in enumerate(np.unique(d)):
        held = d==person
        masked = y.copy()
        masked[held] = np.nan
        prediction[:,held],check,weights,gradient = fit(held,d,nested[i],outer,masked,context)
        accepted.append(weights)
        series.append((gradient,abs(check-anchor[held]).max()))
    gradient,delta = np.max(series,axis=0)
    require(delta<1.e-11 and len(series)==latest['donors'] and prediction.min()>=0 and
            abs(prediction.sum(2)-anchor.sum(1)).max()<1.e-12,'Invalid conditional profiles')
    file = root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=prediction,accepted=np.stack(accepted),roots=roots,rows=rows,roster=roster)
    return dict(file=digest(file),roster=roster,donors=len(series),rows=len(d),
                gradient=gradient,old_gap=delta)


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
        json.dump(dict(plan=PLAN,code=code,study=939,previous=pools.PARENT,methods=NAMES,sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())

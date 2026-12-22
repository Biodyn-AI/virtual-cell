"""934. Separate evidence for donor differences and variation among tumors."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.linalg import cho_factor,cho_solve,helmert
from scipy.special import softmax

from scripts import systems_citrate_distribution as prior
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

sets,base = prior.sets,prior.base
PLAN = 'dee495c4120a896b1e34bcb1a66c91c5757f08cd0be27eff73cc1d9a8822778f'
PROTO = 'docs/systems_citrate_context_plan.md'
CODE = ('scripts/systems_citrate_context.py','scripts/systems_citrate_context_score.py',
        'tests/test_systems_citrate_context.py',*prior.CODE)
MODES = ('no_between','no_within','fixed','pooled','no_null','no_extra','no543','full')
NAMES = ['context934/'+s for s in MODES[:-1]]+['context934']
H = helmert(6).T


def blocks(z,widths,extras):
    """Split 923's visible design into three precursor blocks, paired tissue and forecasts."""
    n = 31+sum(widths)
    require(z.shape[1]==2*n+6+42,'Context width')
    groups = {4:[z[:,:4],z[:,16:20]],5:[z[:,4:9],z[:,20:25]],6:[z[:,10:16],z[:,25:31]]}
    if extras:
        start = 31
        for width in widths:
            groups[width].append(z[:,start:start+width])
            start += width
    reference = np.column_stack([z[:,n:n+(n if extras else 31)],z[:,2*n:2*n+6]])
    return [np.column_stack(group) for group in groups.values()]+[reference,z[:,-42:]]


def predict(contexts,t,dimension):
    """Bayesian model average for each response column, with three fixed controls."""
    n = len(t)
    kernels = [x@x[:n].T/max(1.e-12,np.sum(x[:n]**2)/dimension) for x in contexts]
    kernels.append(np.mean(kernels,axis=0))
    log_evidence,pred = [],[]
    energy = (t*t).sum(0)
    active = energy>=1.e-20
    for kernel in kernels:
        for ratio in (1.,9.):
            covariance = np.eye(n)+ratio*kernel[:n]
            factor = cho_factor(covariance)
            u = cho_solve(factor,t)
            log_det = 2*np.log(np.diag(factor[0])).sum()
            relative = np.divide((u*t).sum(0),energy,out=np.ones_like(energy),where=active)
            log_evidence.append(-.5*(log_det+dimension*np.log(relative)))
            pred.append(ratio*kernel[n:]@u)
    log_evidence = np.asarray(log_evidence)
    pred = np.stack(pred)
    pred[:,:,~active] = 0.
    def average(logs,values):
        # The null prior equals the sum of all nonzero prior probabilities.
        posterior = softmax(np.vstack([logs,np.full(len(energy),np.log(len(logs)))]),axis=0)
        return np.einsum('ic,ijc->jc',posterior[:-1],values),posterior[-1]
    full,null = average(log_evidence,pred)
    pooled,_ = average(log_evidence[-2:],pred[-2:])
    signal = np.einsum('ic,ijc->jc',softmax(log_evidence,axis=0),pred)
    return np.stack([full,pred.mean(0)/2,pooled,signal]),np.where(active,null,1.)


def layers(contexts,t,d,mass):
    """Training rows precede the tumors of one receiving person."""
    n = len(t)
    donors,index = np.unique(d[:n],return_inverse=True)
    require(np.unique(d[n:]).size==1 and d[n] not in donors,'Mixed donors')
    pos = np.r_[index,np.full(len(d)-n,len(donors))]
    share = mass/np.bincount(pos,weights=mass)[pos]
    means = np.eye(len(donors)+1)[pos].T*share
    mean_t = means[:-1,:n]@t
    reduced = [means@x for x in contexts]
    total,prob = predict(reduced,mean_t,len(donors))
    between = np.repeat(total,len(d)-n,axis=1)
    within = np.zeros_like(between)
    second = np.ones_like(prob)
    if n>len(donors):
        # Center all rows, but use sqrt(p) only on the training rows.
        root = np.sqrt(share[:n,None])
        residual = (t-mean_t[index])*root
        centered = [x-mean[pos] for x,mean in zip(contexts,reduced,strict=True)]
        for x in centered:
            x[:n] *= root
        within,second = predict(centered,residual,n-len(donors))
        np.testing.assert_allclose(share[n:]@within,np.zeros((4,t.shape[1])),atol=1.e-12)
    total = between+within
    return np.stack([within[0],between[0],*total[1:],total[0]]),np.stack([prob,second])


def fit(held,d,nested,outer,y,visible,widths):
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
    # Sort by fold membership to keep holdouts outside the training systems.
    order = np.r_[np.flatnonzero(train),np.flatnonzero(held)]
    x = np.column_stack([visible,profiles.reshape(len(d),-1),start])
    mu = w@x[train]
    std = np.sqrt(w@((x[train]-mu)**2)).clip(1.e-6)
    z = np.clip((x[order]-mu)/std,-5.,5.)
    full = blocks(z,widths,True)
    residual = (y[train]/m[train,None]-corrected[train])@H
    estimates,null = layers(full,residual,d[order],m[order])
    smaller,_ = layers(blocks(z,widths,False),residual,d[order],m[order])
    basic,_ = layers(full,r@H,d[order],m[order])
    changes = [*estimates[:-1],smaller[-1],basic[-1],estimates[-1]]
    pred = []
    for mode,shift in zip(MODES,changes,strict=True):
        center = start if mode=='no543' else corrected
        pred.append(base.project(center[held]+shift@H.T))
    return np.stack(pred)*m[held,None],m[held,None]*corrected[held],gradient,null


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
    series,nulls = [],[]
    prediction = np.full((len(NAMES),len(d),6),np.nan)
    for i,person in enumerate(np.unique(d)):
        held = d==person
        masked = y.copy()
        masked[held] = np.nan
        prediction[:,held],check,gradient,null = fit(held,d,nested[i],outer,masked,visible,widths)
        nulls.append(null)
        series.append((gradient,abs(check-anchor[held]).max()))
    gradient,delta = np.max(series,axis=0)
    require(delta<1.e-11 and len(series)==latest['donors'] and prediction.min()>=0 and
            abs(prediction.sum(2)-anchor.sum(1)).max()<1.e-12,'Invalid conditional profiles')
    file = root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=prediction,null=np.stack(nulls),rows=rows,roster=roster)
    return dict(file=digest(file),roster=roster,donors=len(series),rows=len(d),
                gradient=gradient,old_gap=delta)


def issue(root):
    code = {k:digest(REPO/k) for k in CODE}
    require(__debug__ and digest(REPO/PROTO)==PLAN and
            {line[66:]:line[:64] for line in (root/'program.sha256').read_text().splitlines()}==
            {**code,PROTO:PLAN},'Invalid program')
    earlier = sets.record(root.parent/sets.FOLDER/'issued.json',sets.PREV)
    prev = sets.record(root.parent/'2026-12-19-systems-citrate-subsets'/'issued.json',prior.prior.model.PARENT)
    sites = {}
    for site in SITES:
        sites[site] = panel(root,site,earlier['sites'][site],prev['sites'][site])
        print(site,sites[site]['old_gap'],flush=True)
    path = root/'issued.json'
    with path.open('x') as out:
        json.dump(dict(plan=PLAN,code=code,study=934,previous=prior.prior.model.PARENT,methods=NAMES,sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())

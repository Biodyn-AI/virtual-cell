"""1038. Learn the sign of a beneficial exchange between two isotope counts."""
from pathlib import Path
import json
import sys
import numpy as np

from scripts import systems_citrate_bridge as predecessor
from scripts import repeat_citrate_redistribution as base
from scripts.systems_citrate_joint_parent import digest, require, REPO, SITES

prior = predecessor.prior
sets, pools = prior.sets, prior.pools
PLAN = '894d72a9a077058f3b36f436664a4f3bd66e2296ba717c5324e9ed7f4818be9c'
PROTO = 'docs/citrate1038_plan.md'
CODE = ('scripts/citrate1038.py', 'scripts/citrate1038_score.py',
        'tests/test_citrate1038.py', *predecessor.CODE)
RECEIPT = predecessor.RECEIPT
MODES = ('magnitude', 'pooled', 'no_experts', 'no_reference', 'linear', 'displaced', 'double', 'full')
NAMES = ['flow1038/'+k for k in MODES[:-1]]+['flow1038']
I, J = np.triu_indices(6, 1)
INCIDENCE = np.eye(6)[I]-np.eye(6)[J]


def targets(err, unit=None):
    value = np.sign(err) if unit is None else err/unit
    return (value @ INCIDENCE.T)/2.


def correction(edges):
    """Average incoming signed transfers, counting each pair once in each direction."""
    return edges @ INCIDENCE/5.


def design(A, P, R, u, mode):
    k = np.arange(1, 7)
    a = np.sqrt(A)
    features = [a, np.broadcast_to(k-3.5, A.shape), np.broadcast_to((-1.)**k, A.shape)]
    if mode != 'no_reference':
        features.append(np.sqrt(R)-a)
    if mode != 'no_experts':
        features.extend(np.sqrt(P.transpose(1, 0, 2))-a)
    raw = np.stack(features, axis=2)
    rms = np.maximum(1.e-6, np.sqrt(u @ (raw**2).mean(1)))
    z = np.clip(raw/rms, -3., 3.)
    X = z[:, I]-z[:, J]
    if mode != 'linear':
        X = np.concatenate([X, X*(z[:, I]+z[:, J]), np.tanh(X)], axis=2)
    length = max(1.e-6, np.sqrt(u @ (X**2).sum(2).mean(1)))
    return X/length, np.r_[rms, length]


def fit(d, held, mass, A, P, R, truth):
    train = ~held
    require(held.dtype == bool and np.unique(d[held]).size == 1 and
            not np.intersect1d(d[held], d[train]).size and np.isnan(truth[held]).all()
            and np.isfinite(truth[train]).all(), 'Incomplete target exclusion')
    u = train / np.equal.outer(d, d).sum(1)
    u /= u.sum()
    w = u[train]*mass[train]
    edge_weights = np.repeat(w/(15*w.sum()), 15)
    err = truth[train]-A[train]
    unit = max(1.e-6, np.sqrt(u[train] @ (err**2).mean(1)))
    estimates = np.empty((8, held.sum(), 6))
    report = dict(unit=unit, coef=np.zeros((8, 30)), scales=np.zeros((8, 11)),
                  edges=np.zeros((8, held.sum(), 15)), normal_error=np.zeros(8))
    for j, mode in enumerate(MODES):
        if mode == 'pooled':
            continue
        X, scales = design(A, P, R, u, mode)
        train_X = X[train]
        if mode == 'displaced':
            train_X = np.roll(train_X, 1, axis=0)
        size = X.shape[-1]
        rows = train_X.reshape(-1, size)
        left = rows.T*edge_weights
        H = left @ rows + .1*np.eye(size)
        b = left @ targets(err, unit if mode == 'magnitude' else None).ravel()
        coef = np.linalg.solve(H, b)
        report['coef'][j, :size] = coef
        report['scales'][j, :len(scales)] = scales
        report['normal_error'][j] = np.max(np.abs(H @ coef-b))
        edges = X[held] @ coef
        report['edges'][j] = edges
        step = 1.2 if mode == 'double' else .6
        estimates[j] = base.project(A[held]+step*unit*correction(edges))
    wish = np.average(estimates[-1]-A[held], axis=0, weights=mass[held])
    delta = prior.prior.restrict(A[held], wish, np.ones(6, bool))
    estimates[1] = np.maximum(0., A[held]+delta)
    return estimates, report


def panel(root,site,latest,prev,earlier):
    d,y,rows,designs=sets.aligned(root,site,latest)
    full=designs[tuple(prev['measurements'])]
    widths=[v[1] for v in sets.model.LAYOUT[site].values()]
    x=prior.unpack(d,full,widths)
    roster=latest['roster']
    def archived(study,pin):
        folder=root.parent/('2026-12-18-citrate-'+study)
        receipt=sets.record(folder/'issued.json',pin)['sites'][site]
        require(receipt['roster']==roster==prev['roster']==earlier['roster'],'Roster mismatch')
        return np.load(sets.checked(folder/(site+'_pred.npz'),receipt['pred']))
    with archived('512','aebad2448d5744929c59cbd5189b557af6a0e560bad75e5b0b75a53a1cfe3d50') as f:
        np.testing.assert_array_equal(rows,f['rows'])
        nested,outer=f['training'],f['outer']
    with archived('543','fadc85f13c593a50a69d874c3f221f32403fbd817b408a06e51f1c3120d23c88') as f:
        np.testing.assert_array_equal(rows,f['rows'])
        old=f['pred'][f['names'].tolist().index('redistribute/diagonal')]
    folder=root.parent/'2026-12-19-systems-citrate-reallocation'
    with np.load(sets.checked(folder/(site+'_pred.npz'),earlier['file'])) as f:
        np.testing.assert_array_equal(rows,f['rows'])
        deleted=f['deleted']
    ref=x['known'][x['key']]
    require(ref.min()>=0 and ref.sum(1).min()>0.,'Invalid reference')
    R=ref/ref.sum(1,keepdims=True)
    pred=np.full((len(MODES),len(d),6),np.nan)
    changes=np.full_like(pred,np.nan)
    folds=[]
    edges=np.empty((len(MODES),len(d),15))
    baseline=np.full_like(old,np.nan)
    for i,person in enumerate(np.unique(d)):
        h=d==person
        masked=y.copy()
        masked[h]=np.nan
        A,mass,_=prior.prior.anchor(d,h,nested[i],outer,masked)
        baseline[h]=A[h]*mass[h,None]
        require(np.isnan(deleted[i,h]).all() and np.isfinite(deleted[i,~h]).all(),
                'Invalid double deletion')
        A[~h]=deleted[i,~h]
        P=np.where(h[:,None,None],outer,nested[i])/mass[:,None,None]
        est,report=fit(d,h,mass,A,P,R,masked/mass[:,None])
        edges[:,h]=report.pop('edges')
        folds.append(report)
        pred[:,h]=mass[h,None]*est
        changes[:,h]=est-A[h]
    gap=abs(baseline-old).max()
    require(gap<1.e-11 and pred.min()>=0 and abs(pred.sum(2)-old.sum(1)).max()<1.e-12,
            'Invalid reconstructed spectra')
    stats={key:np.stack([f[key] for f in folds]) for key in folds[0]}
    require(stats['normal_error'].max()<1.e-11,'Failed normal equations')
    file=root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=pred,rows=rows,roster=roster,changes=changes,
                 edges=edges,**stats)
    return dict(file=digest(file),roster=roster,donors=len(nested),rows=len(d),old_gap=gap,
                normal_error=stats['normal_error'].max())


def issue(root):
    code={k:digest(REPO/k) for k in CODE}
    require(__debug__ and digest(REPO/PROTO)==PLAN and
            {line[66:]:line[:64] for line in (root/'program.sha256').read_text().splitlines()}==
            {**code,PROTO:PLAN},'Invalid program')
    earlier=sets.record(root.parent/sets.FOLDER/'issued.json',sets.PREV)
    prev=sets.record(root.parent/'2026-12-19-systems-citrate-subsets'/'issued.json',pools.PARENT)
    last=sets.record(root.parent/'2026-12-19-systems-citrate-reallocation'/'issued.json',RECEIPT)
    sites={}
    for site in SITES:
        sites[site]=panel(root,site,earlier['sites'][site],prev['sites'][site],last['sites'][site])
        print(site,sites[site]['old_gap'],flush=True)
    file=root/'issued.json'
    with file.open('x') as out:
        json.dump(dict(plan=PLAN,code=code,study=1038,previous=pools.PARENT,anchor=RECEIPT,
                       methods=NAMES,sites=sites),out,indent=2,allow_nan=False)
    print(digest(file))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())

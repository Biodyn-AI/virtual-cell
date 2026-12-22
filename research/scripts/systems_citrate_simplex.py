"""1029. Empirical log-ratio transport and exact absolute-loss action."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax
from scipy.spatial.distance import cdist

from scripts import systems_citrate_dispersion as predecessor
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

prior=predecessor.prior
sets,pools=prior.sets,prior.pools
PLAN='d239d4bd28d448d07612607b27e2ca0bd1a670bdedb9d63afad37eb94ff16d97'
PROTO='docs/systems_citrate_simplex_plan.md'
CODE=('scripts/systems_citrate_simplex.py','scripts/systems_citrate_simplex_score.py',
      'scripts/systems_citrate_simplex_proper.py','tests/test_systems_citrate_simplex.py',*predecessor.CODE)
RECEIPT=predecessor.RECEIPT
MODES=('raw','pooled','additive','displaced','uniform','mean','small','full')
NAMES=['simplex1029/'+k for k in MODES[:-1]]+['simplex1029']


def logshare(x,offset):
    z=np.log(x+offset)
    return z-z.mean(-1,keepdims=True)


def restore(x,offset):
    return prior.prior.base.project((1+6*offset)*softmax(x,axis=1)-offset)


def allocate(x,w):
    """Fill all constant-slope segments in cost order with a proportional tie."""
    order=np.argsort(x,axis=0)
    steps=np.diff(np.sort(x,axis=0),axis=0,prepend=0.)
    cost=np.round(np.cumsum(w[order],axis=0)-w[order],13)
    indices=np.argsort(cost,axis=None)
    capacity=steps.ravel()[indices].cumsum()
    cutoff=cost.flat[indices[np.searchsorted(capacity,min(1.,capacity[-1]))]]
    base=np.sum(steps*(cost<cutoff),axis=0)
    left=np.sum(steps*(cost==cutoff),axis=0)
    require(left.sum()>0,'Empty tied segments')
    return base+max(0.,1.-base.sum())*left/left.sum()


def regression(d,K,residual):
    """Training rows precede the queries. Block inverse gives deleted errors."""
    n=len(d)
    same=np.equal.outer(d,d)
    penalty=same.sum(1)
    Q=np.linalg.inv(K[:n,:n]+np.diag(penalty))
    solved=Q@residual
    errors=np.empty_like(solved)
    for person in np.unique(d):
        h=d==person
        errors[h]=np.linalg.solve(Q[h][:,h],solved[h])
    errors-=np.average(errors,axis=0,weights=1./penalty)
    return K[n:,:n]@solved,errors


def fit(d,held,inputs,bank,mass,A,truth):
    train=~held
    require(held.dtype==bool and np.unique(d[held]).size==1 and
            not np.intersect1d(d[held],d[train]).size and np.isnan(truth[held]).all()
            and np.isfinite(truth[train]).all(),'Incomplete target exclusion')
    same=np.equal.outer(d,d)
    count=same.sum(1)[train]
    u=mass[train]/count
    u/=u.sum()
    def block(z):
        f=z-u@z[train]
        f/=max(1.e-4,np.sqrt(u@(f[train]**2).sum(1)))
        return f/np.maximum(1.,np.linalg.norm(f,axis=1,keepdims=True)/3.)
    within=inputs-(same@(mass[:,None]*inputs))/(same@mass)[:,None]
    disagreement=(bank-bank.mean(1,keepdims=True)).reshape(len(d),-1)
    F=np.column_stack([block(inputs),block(disagreement),block(within)])/np.sqrt(3.)
    n=train.sum()
    a=A[held]
    est=np.empty((len(MODES),len(a),6))
    wm=np.empty((len(MODES),len(a),n))
    samples=np.empty((*wm.shape,6))
    for j in (0,2,3,4,6,7):
        X=np.vstack([np.roll(F[train],1,axis=0) if j==3 else F[train],F[held]])
        proximity=np.exp(-.5*cdist(X,X,'sqeuclidean'))
        K=.25+.25*(X@X.T)+.5*proximity
        weights=np.ones((len(a),n)) if j==4 else .5+.5*proximity[n:,:n]
        weights/=count
        wm[j]=weights/weights.sum(1,keepdims=True)
        offset=.001 if j==6 else .01
        residual=truth[train]-A[train] if j==2 else (
            logshare(truth[train],offset)-logshare(A[train],offset))
        loc,z=regression(d[train],K,residual)
        for t,anchor in enumerate(a):
            delta=residual if j==0 else loc[t]+z
            cloud=(prior.prior.base.project(anchor+delta) if j==2 else
                   restore(logshare(anchor,offset)+delta,offset))
            samples[j,t]=cloud
            est[j,t]=allocate(cloud,wm[j,t])
    est[5]=np.einsum('ij,ijk->ik',wm[7],samples[7])
    wish=np.average(est[7]-a,axis=0,weights=mass[held])
    est[1]=np.maximum(0.,a+prior.prior.restrict(a,wish,np.ones(6,bool)))
    for j in [1,5]:
        wm[j]=wm[7]
        samples[j]=est[j,:,None]
    require(samples.min()>=0 and np.max(abs(samples.sum(-1)-1.))<1.e-11 and
            wm.min()>0 and np.max(abs(wm.sum(-1)-1.))<1.e-12,'Invalid empirical law')
    return est,wm,samples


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
    inputs=prior.visible(x,1.-x['raw'][:len(d),9])
    pred=np.full((len(MODES),len(d),6),np.nan)
    changes=np.full_like(pred,np.nan)
    weights=np.zeros((len(MODES),len(d),len(d)))
    samples=np.full((*weights.shape,6),1./6.)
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
        bank=np.where(h[:,None,None],outer,nested[i])/mass[:,None,None]
        est,w,z=fit(d,h,inputs,bank,mass,A,masked/mass[:,None])
        ix=h[:,None]&~h
        weights[:,ix]=w.reshape(len(MODES),-1)
        samples[:,ix]=z.reshape(len(MODES),-1,6)
        pred[:,h]=mass[h,None]*est
        changes[:,h]=est-A[h]
    gap=abs(baseline-old).max()
    require(gap<1.e-11 and pred.min()>=0 and abs(pred.sum(2)-old.sum(1)).max()<1.e-12,
            'Invalid reconstructed spectra')
    file=root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=pred,rows=rows,roster=roster,changes=changes,
                 weights=weights,samples=samples)
    return dict(file=digest(file),roster=roster,donors=len(nested),rows=len(d),old_gap=gap,
                support=int((weights[-1]>0).sum()))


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
        json.dump(dict(plan=PLAN,code=code,study=1029,previous=pools.PARENT,anchor=RECEIPT,
                       methods=NAMES,sites=sites),out,indent=2,allow_nan=False)
    print(digest(file))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())

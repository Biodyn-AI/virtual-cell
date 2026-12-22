"""1045. Calibrate a conditional path law with paired tissue, then invert it."""
import json
from pathlib import Path
import sys
import numpy as np

from scripts import citrate1038 as predecessor
from scripts import systems_citrate_bridge as bridge
from scripts import repeat_citrate_redistribution as base
from scripts.systems_citrate_joint_parent import digest, require, REPO, SITES

prior = bridge.prior
sets, pools = prior.sets, prior.pools
PLAN = 'a43819535d2e6d130155cd9150db644b638212d6f86802eb5c76964d3844fbd5'
PROTO = 'docs/citrate1045_plan.md'
CODE = ('scripts/citrate1045.py','scripts/citrate1045_score.py',
        'tests/test_citrate1045.py',*predecessor.CODE)
RECEIPT = predecessor.RECEIPT
MODES = ('unpaired','pooled','first','linear','uniform','displaced','direct','full')
NAMES = ['inverse1045/'+k for k in MODES[:-1]]+['inverse1045']
CHANNELS = ('full','unpaired','first','linear','uniform')
RIDGES = (.1,.01,1.)


def tilt(p, f, b):
    """Tilt positive prior mass only. Each group is normalized separately."""
    z = np.einsum('ngsj,nj->ngs',f,b)
    peak = np.where(p>0.,z,-np.inf).max(2,keepdims=True)
    probability = p*np.exp(np.where(p>0.,z-peak,-np.inf))
    norm = probability.sum(2,keepdims=True)
    return probability/norm, (peak+np.log(norm))[:,:,0]


def project(p, f, weights, ridge, linear=False):
    """Solve grouped log partitions with damped Newton steps, one problem per row."""
    require(p.shape==f.shape[:3] and weights.shape==p.shape[:2] and ridge>0 and
            p.min()>=0 and weights.min()>=0 and abs(p.sum(2)-1.).max()<1.e-10 and
            abs(weights.sum(1)-1.).max()<1.e-10,'Invalid grouped prior')
    n,d = len(p),f.shape[-1]
    b = np.zeros((n,d))
    def evaluate(coefficients):
        q, partition = tilt(p,f,coefficients)
        return q, (weights*partition).sum(1)+.5*ridge*(coefficients**2).sum(1)
    for _ in range(60):
        q, loss = evaluate(b)
        group = np.einsum('ngs,ngsj->ngj',q,f)
        grad = np.einsum('ng,ngj->nj',weights,group)+ridge*b
        gap = abs(grad).max()
        if gap<2.e-10:
            break
        centered = (f-group[:,:,None,:]).reshape(n,-1,d)
        weighted = (q*weights[:,:,None]).reshape(n,-1,1)*centered
        curvature = centered.transpose(0,2,1)@weighted+ridge*np.eye(d)
        step = np.linalg.solve(curvature,grad[:,:,None])[:,:,0]
        if linear:
            b = -step
            q,_ = evaluate(b)
            gap = abs((curvature@b[:,:,None])[:,:,0]+grad).max()
            break
        rate = np.ones(n)
        descent = (grad*step).sum(1)
        while True:
            trial = b-rate[:,None]*step
            bad = evaluate(trial)[1]>loss-1.e-4*rate*descent+1.e-14
            if not bad.any():
                b = trial
                break
            rate[bad] *= .5
            require(rate.min()>1.e-12,'No inverse descent')
    require(gap<1.e-8 and q.min()>=0. and abs(q.sum(2)-1.).max()<1.e-10,'Uncertified projection')
    return q,b,float(gap)


def prepare(x):
    """There are at most four ordered removal patterns per positive citrate count."""
    n = len(x['key'])
    k = np.arange(1,7)[:,None]
    j = k-np.array([0,0,1,1])
    l = j-np.array([0,1,0,1])
    legal = (j<=5)&(l>=0)&(l<=4)
    code = np.concatenate([np.eye(6)[j.clip(0,5),1:],np.eye(5)[l.clip(0,4),1:]],2)
    positive = np.repeat(np.stack([j>0,l>0],axis=2),[5,4],axis=2)
    obs = x['observed'][:,None,None,:]
    stats = (code-positive*obs)*x['reliability'][:,None,None,:]/np.sqrt(obs+.04)
    channels, duals, gap = {}, [], 0.
    mass = x['m0']
    for key in CHANNELS:
        path = x['uniform' if key=='uniform' else 'path']
        P = path[:,k-1,j.clip(0,5),l.clip(0,4)]*legal
        require(abs(P.sum(2)-1.).max()<1.e-10,'Missing removal pattern')
        F = stats.copy()
        if key=='first':
            F[:,:,:,5:] = 0.
        b = np.zeros((len(mass),9))
        if key!='unpaired':
            _,b,error = project(P[n:],F[n:],x['known'],.1,linear=key=='linear')
            gap = max(gap,error)
        duals.append(b)
        # Match the same removal states across the two tissues, even when their priors differ.
        attenuated = b*(mass/(mass+.02))[:,None]
        transfer,_ = tilt(P[:n],F[n:][x['key']],attenuated[x['key']])
        require(abs(transfer.sum(2)-1.).max()<1.e-10,'Transfer changed input mass')
        channels[key] = (transfer,F[:n])
    return channels,dict(reference_dual=np.stack(duals),reference_gap=gap)


def directions(A, T, F, linear=False):
    """Release the citrate marginal only after transferring the conditional odds."""
    start = .98*A+.02/6.
    p = (T*start[:,:,None]).reshape(len(A),1,-1)
    f = F.reshape(len(A),1,-1,9)
    weights = np.ones((len(A),1))
    result, duals, gap = [], [], 0.
    def discrepancy(law):
        return (np.einsum('ngs,ngsj->nj',law,f)**2).sum(1)
    for ridge in RIDGES:
        q,b,err = project(p,f,weights,ridge,linear)
        if ridge==RIDGES[0]:
            mismatch = np.c_[discrepancy(p),discrepancy(q)]
        if linear:
            z = np.einsum('ngsj,nj->ngs',f,b)
            change = p*(z-(p*z).sum(2,keepdims=True))
        else:
            change = q-p
        delta = change.reshape(len(A),6,4).sum(2)
        require(abs(delta.sum(1)).max()<1.e-10,'Invalid marginal')
        result.append(delta)
        duals.append(b)
        gap = max(gap,err)
    return np.stack(result,2),np.stack(duals,1),gap,mismatch


def design(D,u):
    scale = np.maximum(1.e-6,np.sqrt(u@(D**2).sum(1)))
    centered = np.eye(6)-1./6.
    blocks = []
    for d in (D*np.array([1.,.5,.5])/scale).transpose(2,0,1):
        blocks.extend([d[:,:,None],.5*centered[None]*d[:,None,:]])
    X = np.concatenate(blocks,axis=2)
    length = max(1.e-6,np.sqrt(u@(X**2).sum((1,2))))
    return X/length,np.r_[scale,length]


def fit(d,held,mass,A,channels,truth):
    train = ~held
    require(held.dtype==bool and np.unique(d[held]).size==1 and
            not np.intersect1d(d[held],d[train]).size and np.isnan(truth[held]).all()
            and np.isfinite(truth[train]).all(),'Incomplete target exclusion')
    u = train / np.equal.outer(d,d).sum(1)
    u /= u.sum()
    w = u[train]*mass[train]
    w /= w.sum()
    err = truth[train]-A[train]
    unit = max(1.e-6,np.sqrt(u[train]@(err**2).mean(1)))
    est = np.full((len(MODES),held.sum(),6),np.nan)
    report = dict(unit=unit,coef=np.zeros((8,21)),scales=np.zeros((8,4)),
                  inverse_gap=np.zeros(5),fit_gap=np.zeros(8))
    tumor_duals = []
    for i,channel in enumerate(CHANNELS):
        D,b,gap,mismatch = directions(A,*channels[channel],linear=channel=='linear')
        report['inverse_gap'][i] = gap
        tumor_duals.append(b)
        if channel=='full':
            require(np.all(mismatch[:,1]<=mismatch[:,0]+1.e-10),'Increased discrepancy')
            report['mismatch'] = mismatch
            report['central'] = D[:,:,0]
            est[MODES.index('direct')] = base.project(A[held]+D[held,:,0])
        X,scales = design(D,u)
        for key in (('full','displaced') if channel=='full' else (channel,)):
            j = MODES.index(key)
            source = np.roll(X[train],1,axis=0) if key=='displaced' else X[train]
            slope,grad,_ = base.solve_fit(source,err/unit,w,.25,False,False)
            report['coef'][j] = slope
            report['scales'][j] = scales
            report['fit_gap'][j] = grad
            est[j] = base.project(A[held]+unit*(X[held]@slope))
    report['tumor_dual'] = np.stack(tumor_duals)
    wish = np.average(est[-1]-A[held],axis=0,weights=mass[held])
    delta = prior.prior.restrict(A[held],wish,np.ones(6,bool))
    est[1] = np.maximum(0.,A[held]+delta)
    return est,report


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
    channels,reference=prepare(bridge.visible(x))
    pred=np.full((len(MODES),len(d),6),np.nan)
    changes=np.full_like(pred,np.nan)
    folds=[]
    diagnostics=np.empty((len(d),4))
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
        est,report=fit(d,h,mass,A,channels,masked/mass[:,None])
        transfer=channels['full'][0][h]
        B=.98*A[h]+.02/6.
        preserved=(transfer*B[:,:,None]).sum(2)
        diagnostics[h,:2]=report['mismatch'][h]
        diagnostics[h,2]=.5*abs(preserved-B).sum(1)
        diagnostics[h,3]=.5*abs(report['central'][h]).sum(1)
        folds.append(report)
        pred[:,h]=mass[h,None]*est
        changes[:,h]=est-A[h]
    gap=abs(baseline-old).max()
    require(gap<1.e-11 and pred.min()>=0 and abs(pred.sum(2)-old.sum(1)).max()<1.e-12,
            'Invalid reconstructed spectra')
    stats={key:np.stack([f[key] for f in folds]) for key in folds[0]}
    require(stats['fit_gap'].max()<1.e-8 and diagnostics[:,2].max()<1.e-10,'Failed final fit')
    means=np.mean([diagnostics[d==k].mean(0) for k in np.unique(d)],axis=0)
    file=root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=pred,rows=rows,roster=roster,changes=changes,
                 diagnostics=diagnostics,**reference,**stats)
    return dict(file=digest(file),roster=roster,donors=len(nested),rows=len(d),old_gap=gap,
                reference_gap=reference['reference_gap'],inverse_gap=stats['inverse_gap'].max(),
                fit_gap=stats['fit_gap'].max(),mismatch_and_movement=means.tolist())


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
        json.dump(dict(plan=PLAN,code=code,study=1045,previous=pools.PARENT,anchor=RECEIPT,
                       methods=NAMES,sites=sites),out,indent=2,allow_nan=False)
    print(digest(file))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())

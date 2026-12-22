"""1027. Compare variance laws for historical citrate reconstruction."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import stdtr,softmax

from scripts import systems_citrate_reallocation as prior
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

sets,pools = prior.sets,prior.pools
PLAN = '2bbc6ce50437ad2a8dd24f295cc0d3a0b2bbd805b2ff0e6ed3f77187bc66bf0b'
PROTO = 'docs/systems_citrate_dispersion_plan.md'
CODE = ('scripts/systems_citrate_dispersion.py','scripts/systems_citrate_dispersion_score.py',
        'tests/test_systems_citrate_dispersion.py',*prior.CODE)
RECEIPT = '83b1335d5e515951191cd239631327d4a42c5e5ea5a8f825fab3ab7ffe10f4d0'
MODES = ('constant','pooled','no_features','displaced','count','equal','iid','full')
NAMES = ['dispersion1027/'+k for k in MODES[:-1]]+['dispersion1027']


def laws(bank,mass,train):
    """bank holds six conditional share estimates on each row. No outcomes."""
    p=(bank.mean(1)+.02/6.)/1.02
    size=mass[:,None]+.02
    one=np.ones_like(p)
    raw=np.stack([one,one/size,np.sqrt(p*(1.-p)/size),p,
                  np.sqrt(bank.var(1)+.005**2)],axis=1)
    return raw/np.sqrt((raw[train]**2).mean(0))


def predict(C,held,s,a,error,people):
    """Marginal Student distributions using a common training precision."""
    train=~held
    n=train.sum()
    z=error[:,None]/s[train]
    B=C[train][:,train]
    transfer=C[held][:,train]
    rhs=np.column_stack([z.reshape(n,-1),transfer.T])
    solved=np.linalg.solve(B,rhs)
    coeff=solved[:,:30]
    D=.25+(z*coeff.reshape(z.shape)).sum(0)
    center=a[:,None]+s[held]*(transfer@coeff).reshape(s[held].shape)
    conditional=C.diagonal()[held]-(transfer*solved[:,30:].T).sum(1)
    spread=s[held]*np.sqrt(conditional[:,None,None]*D/(n+4))
    evidence=-np.log(s[train]).sum(0)-.5*(n+4)*np.log(D)
    return center,spread,softmax(evidence*(people/(2.*n)),axis=0)


def allocate(center,spread,w,df):
    """Invert the six mixture CDFs at the common free-channel probability."""
    require(spread.min()>0 and np.isfinite(center).all(),'Invalid marginals')
    left=np.zeros((len(center),1))
    right=np.ones_like(left)
    for _ in range(52):
        p=.5*(left+right)
        lo=np.zeros_like(center[:,0])
        hi=np.ones_like(lo)
        for _ in range(50):
            x=.5*(lo+hi)
            cdf=(w*stdtr(df,(x[:,None]-center)/spread)).sum(1)
            lo,hi=np.where(cdf<p,x,lo),np.where(cdf<p,hi,x)
        below=x.sum(1,keepdims=True)<1.
        left,right=np.where(below,p,left),np.where(below,right,p)
    require(abs(x.sum(1)-1.).max()<1.e-10,'Failed marginal allocation')
    # Remove roundoff only. The equality constraint was solved before normalizing.
    return x/x.sum(1,keepdims=True)


def fit(d,held,inputs,bank,mass,A,truth):
    train=~held
    require(held.dtype==bool and np.unique(d[held]).size==1 and
            not np.intersect1d(d[held],d[train]).size and np.isnan(truth[held]).all()
            and np.isfinite(truth[train]).all(),'Incomplete target exclusion')
    same=np.equal.outer(d,d)
    u=mass[train]/same.sum(1)[train]
    u/=u.sum()
    def block(z):
        f=z-u@z[train]
        f/=max(1.e-4,np.sqrt(u@(f[train]**2).sum(1)))
        return f/np.maximum(1.,np.linalg.norm(f,axis=1,keepdims=True)/3.)
    within=inputs-(same@(mass[:,None]*inputs))/(same@mass)[:,None]
    disagreement=(bank-bank.mean(1,keepdims=True)).reshape(len(d),-1)
    F=np.column_stack([block(inputs),block(disagreement),block(within)])/np.sqrt(3.)
    kernel=.2*(1.+F@F.T)
    noise=.35*same+.65*np.eye(len(d))
    s=laws(bank,mass,train)
    a=A[held]
    def forecast(C,scale):
        return predict(C,held,scale,a,truth[train]-A[train],len(np.unique(d[train])))
    c,b,w=forecast(kernel+noise,s)
    shifted=s.copy()
    shifted[train]=np.roll(shifted[train],1,axis=0)
    df=train.sum()+4
    estimates=np.empty((len(MODES),len(a),6))
    for j,k in [(0,0),(4,2)]:
        estimates[j]=allocate(c[:,[k]],b[:,[k]],np.ones((1,6)),df)
    estimates[2]=allocate(*forecast(.2+noise,s),df)
    estimates[3]=allocate(*forecast(kernel+noise,shifted),df)
    estimates[5]=allocate(c,b,np.full_like(w,.2),df)
    estimates[6]=allocate(*forecast(kernel+np.eye(len(d)),s),df)
    estimates[7]=allocate(c,b,w,df)
    wish=np.average(estimates[7]-a,axis=0,weights=mass[held])
    estimates[1]=a+prior.prior.restrict(a,wish,np.ones(6,bool))
    return np.maximum(0.,estimates),w,c,b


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
    weights=np.empty((len(nested),5,6))
    centers=np.empty((len(d),5,6))
    spreads=np.empty_like(centers)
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
        est,weights[i],centers[h],spreads[h]=fit(d,h,inputs,bank,mass,A,masked/mass[:,None])
        pred[:,h]=mass[h,None]*est
        changes[:,h]=est-A[h]
    gap=abs(baseline-old).max()
    require(gap<1.e-11 and pred.min()>=0 and abs(pred.sum(2)-old.sum(1)).max()<1.e-12,
            'Invalid reconstructed spectra')
    file=root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=pred,rows=rows,roster=roster,changes=changes,
                 weights=weights,centers=centers,spreads=spreads)
    return dict(file=digest(file),roster=roster,donors=len(nested),rows=len(d),old_gap=gap,
                weights=weights.mean((0,2)).tolist(),by_channel=weights.mean(0).tolist())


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
        json.dump(dict(plan=PLAN,code=code,study=1027,previous=pools.PARENT,anchor=RECEIPT,
                       methods=NAMES,sites=sites),out,indent=2,allow_nan=False)
    print(digest(file))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())

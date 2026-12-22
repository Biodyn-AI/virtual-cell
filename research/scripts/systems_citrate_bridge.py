"""1032. Estimate paired corrections from a joint distribution on two losses."""
from math import comb
from pathlib import Path
import json
import sys
import numpy as np

from scripts import systems_citrate_simplex as predecessor
from scripts import repeat_citrate_redistribution as base
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

prior=predecessor.prior
sets,pools=prior.sets,prior.pools
PLAN='dd87b423315ca5a05a8162ec2411a1ece576b1b0c2903f552338c6568d14ffd2'
PROTO='docs/systems_citrate_bridge_plan.md'
CODE=('scripts/systems_citrate_bridge.py','scripts/systems_citrate_bridge_score.py',
      'tests/test_systems_citrate_bridge.py',*predecessor.CODE)
RECEIPT=predecessor.RECEIPT
MODES=('first','pooled','uniform','unpaired','separate','displaced','regression','full')
NAMES=['bridge1032/'+k for k in MODES[:-1]]+['bridge1032']


def pathlaw(q,uniform):
    """Pr(J,L | K) by two draws without replacement within the four-position group."""
    require(q.shape[1:]==(5,3) and np.min(q)>=0,'Invalid incoming count table')
    table=np.zeros((len(q),6,6,5))
    for k in range(1,7):
        states=[(k-a,a) for a in range(3) if 0<=k-a<=4]
        total=sum(q[:,b,a] for b,a in states)
        for b,a in states:
            fair=comb(4,b)*comb(2,a)/comb(6,k)
            fraction=np.divide(q[:,b,a],total,out=np.full(len(q),fair),where=total>0.)
            weight=.98*fraction+.02*fair
            size,heavy=(6,k) if uniform else (4,b)
            for i,first in enumerate([size-heavy,heavy]):
                if first==0:
                    continue
                rest=heavy-i
                for j,second in enumerate([size-1-rest,rest]):
                    if second>0:
                        table[:,k-1,k-i,k-i-j]+=weight*first*second/(size*(size-1))
    require(table.min()>=0 and np.max(abs(table.sum((2,3))-1.))<1.e-12,'Invalid count bridge')
    return table


def moments(table,anchor):
    """Compute positive conditional shapes and full influence covariances."""
    smoothed=.98*anchor+.02/6.
    joint=smoothed[:,:,None]*table.reshape(len(table),6,-1)
    marginal=joint.sum(1)
    j,h=np.indices((6,5)).reshape(2,-1)
    coded=np.c_[np.eye(6)[j,1:],np.eye(5)[h,1:]]
    active=np.repeat(np.column_stack([j>0,h>0]),[5,4],axis=1)
    support=marginal@active
    theta=(marginal@coded)/support
    influence=(coded[None]-active[None]*theta[:,None])/support[:,None]
    weighted=marginal[:,:,None]*influence
    cov=influence.transpose(0,2,1)@weighted
    cross=joint@influence-smoothed[:,:,None]*weighted.sum(1)[:,None]
    require(np.max(abs(cross.sum(1)))<1.e-11 and np.min(support)>0.,'Uncentered moments')
    return theta,cross,cov


def visible(x):
    """Keep distinct full input and return proxies, including unsupported measurements."""
    lactate,malate,glu,pyruvate,asp,gln,*extras=x['companions']
    combine=sets.model.combine
    def extra(width):
        total=np.zeros((len(lactate),width))
        for z in extras:
            if z.shape[1]==width:
                total+=z*(z[:,1:].sum(1)>0.)[:,None]
        total[total.sum(1)==0.,0]=1.
        return total/total.sum(1,keepdims=True)
    U=combine(combine(lactate,pyruvate),extra(4),weight=.25)
    V=combine(asp,malate,weight=.25)
    G=combine(combine(glu,gln),extra(6),weight=.25)
    succinate=extra(5)
    H=combine(succinate,malate,weight=.25)
    incoming=pools.carbon.joint(np.column_stack([U,V,x['raw'][:,9]]))
    measured=np.column_stack([G[:,1:],H[:,1:]])
    mass=np.repeat(np.c_[G[:,1:].sum(1),H[:,1:].sum(1)],[5,4],axis=1)
    observed=np.divide(measured,mass,where=mass>0,out=np.zeros_like(mass))
    m0=x['known'].sum(1)
    require(np.min(m0)>0,'Unlabeled matched sample')
    return dict(observed=observed,reliability=mass/(mass+.02),key=x['key'],m0=m0,
                known=x['known']/m0[:,None],path=pathlaw(incoming,False),
                uniform=pathlaw(incoming,True),succinate=succinate[:,1:].sum(1)>0)


def complete(A,x,uniform):
    return moments(x['uniform' if uniform else 'path'],np.vstack([A,x['known']]))


def direct(stats,x,mode):
    """One nine-variable linear system per tumor, accounting for shared evidence."""
    means,cross,cov=stats
    n=len(x['key'])
    ref=n+x['key']
    error=x['observed']-means
    D=x['reliability'][:n].copy()
    mass=x['m0'][x['key']]
    B=x['reliability'][ref]*(mass/(mass+.02))[:,None]
    if mode=='first':
        B[:,5:]=D[:,5:]=0.
    if mode=='unpaired':
        B[:]=0.
    joint=cov[:n]+cov[ref]*B[:,None,:]*B[:,:,None]
    if mode=='separate':
        joint[:,:5,5:]=0.
        joint[:,5:,:5]=0.
    V=joint*D[:,None,:]*D[:,:,None]+.04*np.eye(9)
    R=D*(error[:n]-B*error[ref])
    # V is symmetric. Solve against C D to retain all nine individual directions.
    influence=np.linalg.solve(V,(cross[:n]*D[:,None,:]).transpose(0,2,1))
    F=influence.transpose(0,2,1)*R[:,None,:]
    require(np.max(abs(F.sum(1)))<1.e-10,'Correction changed total')
    return F,R


def design(F,R,mode):
    if mode=='regression':
        H=np.eye(6)-1./6.
        return (R[:,None,:,None]*H[None,:,None,:]).reshape(len(F),6,54)
    return np.concatenate([F.sum(2,keepdims=True),.5*F[:,:,:5].sum(2,keepdims=True),
                           .5*F[:,:,5:].sum(2,keepdims=True),.5*F],axis=2)


def fit(d,held,inputs,mass,A,truth):
    train=~held
    require(held.dtype==bool and np.unique(d[held]).size==1 and
            not np.intersect1d(d[held],d[train]).size and np.isnan(truth[held]).all()
            and np.isfinite(truth[train]).all(),'Incomplete target exclusion')
    count=np.equal.outer(d,d).sum(1)[train]
    u=1./count
    u/=u.sum()
    w=u*mass[train]
    w/=w.sum()
    target=truth[train]-A[train]
    unit=max(1.e-6,np.sqrt(u@(target*target).mean(1)))
    stats=complete(A,inputs,False)
    est=np.empty((len(MODES),held.sum(),6))
    report=dict(coef=np.zeros((8,54)),scale=np.zeros(8),gradient=np.zeros(8),unit=unit)
    for j,key in enumerate(MODES):
        if key=='pooled':
            continue
        F,R=direct(complete(A,inputs,True) if key=='uniform' else stats,inputs,key)
        X=design(F,R,key)
        scale=max(1.e-6,np.sqrt(u@(X[train]**2).sum((1,2))))
        fit_X=np.roll(X[train],1,axis=0) if key=='displaced' else X[train]
        b,g,_=base.solve_fit(fit_X/scale,target/unit,w,.25,False,False)
        report['coef'][j,:len(b)]=b
        report['scale'][j]=scale
        report['gradient'][j]=g
        est[j]=base.project(A[held]+(unit/scale)*(X[held]@b))
        if key=='full':
            effects=b[0]+.5*np.repeat(b[1:3],[5,4])+.5*b[3:]
            terms=(unit/scale)*F[held]*effects
            report.update(direction=F[held],contrast=R[held],
                          blocks=np.stack([terms[:,:,:5].sum(2),terms[:,:,5:].sum(2)],1))
    wish=np.average(est[-1]-A[held],axis=0,weights=mass[held])
    est[1]=np.maximum(0.,A[held]+prior.prior.restrict(A[held],wish,np.ones(6,bool)))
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
    inputs=visible(x)
    pred=np.full((len(MODES),len(d),6),np.nan)
    changes=np.full_like(pred,np.nan)
    folds=[]
    local=dict(direction=np.empty((len(d),6,9)),contrast=np.empty((len(d),9)),blocks=np.empty((len(d),2,6)))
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
        est,report=fit(d,h,inputs,mass,A,masked/mass[:,None])
        for k,v in local.items():
            v[h]=report.pop(k)
        folds.append(report)
        pred[:,h]=mass[h,None]*est
        changes[:,h]=est-A[h]
    gap=abs(baseline-old).max()
    require(gap<1.e-11 and pred.min()>=0 and abs(pred.sum(2)-old.sum(1)).max()<1.e-12,
            'Invalid reconstructed spectra')
    stats={key:np.stack([f[key] for f in folds]) for key in folds[0]}
    n=len(d)
    supported=(inputs['reliability'][:n,[0,5]]>0.).sum(0)
    coverage=dict(five=int(supported[0]),four=int(supported[1]),
                  succinate=int(inputs['succinate'][:n].sum()))
    # Average within person before averaging over the panel.
    moves=.5*abs(local['blocks']).sum(2)
    amount=np.mean([moves[d==p].mean(0) for p in np.unique(d)],axis=0)
    file=root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=pred,rows=rows,roster=roster,changes=changes,
                 **local,**stats,**inputs)
    return dict(file=digest(file),roster=roster,donors=len(nested),rows=len(d),old_gap=gap,
                coverage=coverage,blocks=amount.tolist(),max_gradient=stats['gradient'].max())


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
        json.dump(dict(plan=PLAN,code=code,study=1032,previous=pools.PARENT,anchor=RECEIPT,
                       methods=NAMES,sites=sites),out,indent=2,allow_nan=False)
    print(digest(file))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())

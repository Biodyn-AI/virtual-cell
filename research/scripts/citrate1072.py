"""1072. Normal-reference calibration of a family of source-trained chemical priors."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.distance import cdist

from scripts import citrate1060 as previous
from scripts import citrate1056 as old
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES
from scripts.systems_citrate_auxiliary_test import checked,record

PLAN='ca5c71e884becb22926a27cc6a839c53f0dbbbcb06ad4c4addacc46a5d4bf6ed'
PROTO='docs/citrate1072_plan.md'
CODE=('scripts/citrate1072.py','scripts/citrate1072_score.py','tests/test_citrate1072.py',*previous.CODE)
PRIOR='6dd2be0bb373a271712e1a9a7d2b4bba2ef5879810a41671c04a49cd6e7ab385'
CONTROLS=('no_reference1072','weights_only1072','fixed_delta1072','raw_distance1072',
          'uniform1072','mean1072','no_chem1072','chem1072')
NAMES=(*previous.NAMES,*CONTROLS,'calibrate1072')
ALPHA=np.tile([0.,.5,1.],2)


def median(values,weights):
    """Allocate mass along the least costly coordinate gaps of the weighted L1 problem."""
    order=np.argsort(values,axis=0,kind='stable')
    levels=np.take_along_axis(values,order,axis=0)
    cost=2*np.cumsum(weights[order],axis=0)[:-1]-1
    gaps=np.diff(levels,axis=0)
    solution=levels[0].copy()
    remaining=1.-solution.sum()
    while remaining>1.e-14 and np.any(gaps>0):
        slope=cost[gaps>0].min()
        active=cost<=slope+1.e-12
        capacity=(gaps*active).sum(0)
        amount=min(remaining,capacity.sum())
        solution+=capacity*(amount/capacity.sum())
        remaining-=amount
        gaps[active]=0.
    require(abs(solution.sum()-1.)<1.e-10 and solution.min()>=0,'Invalid median')
    return solution


def uncalibrated(x,chem,y,w,t,r,chemical_t,chemical_r):
    """No receiving normal citrate composition is supplied to the source fit."""
    project=old.previous.base.project
    priors_t,priors_r,factors,raw=[],[],[],[]
    center=w@y
    responses=np.hstack([y-((1-a)*center+a*chem) for a in ALPHA[:3]])
    for h in (.04,.4):
        def kernel(a,b):
            return np.exp(-cdist(a,b,'sqeuclidean')/h)
        matrix=kernel(x,x)+np.diag(.02/w)
        kt,kr=kernel(t,x),kernel(r,x)
        solve=np.linalg.solve(matrix,np.column_stack([responses,kr.T]))
        residual=solve[:,:18]
        reference=solve[:,18:].T
        similarity=np.exp(-np.sum((t-r)**2,axis=1)/h)
        variance=1.-(kr*reference).sum(1)
        covariance=similarity-(kt*reference).sum(1)
        require(variance.min()>0,'Nonpositive conditional variance')
        factor=np.clip(covariance/variance,0,1)
        for i,a in enumerate(ALPHA[:3]):
            delta=residual[:,i*6:i*6+6]
            priors_t.append(project((1-a)*center+a*chemical_t+kt@delta))
            priors_r.append(project((1-a)*center+a*chemical_r+kr@delta))
            factors.append(factor)
            raw.append(similarity)
    return tuple(np.stack(v,axis=1) for v in (priors_t,priors_r,factors,raw))


def transfer(packets,labels,target):
    sites=old.sources(target)
    if target not in SITES or set(labels)!=set(sites):
        raise ValueError('Only opposite program tumor labels allowed')
    def pooled(key):
        return np.concatenate([packets[s][key] for s in sites])
    counts=np.concatenate([np.equal.outer(packets[s]['d'],packets[s]['d']).sum(1) for s in sites])
    w=pooled('m')/counts
    w/=w.sum()
    y=np.concatenate([labels[s] for s in sites])/pooled('m')[:,None]
    np.testing.assert_allclose(y.sum(1),1.,atol=1.e-9,rtol=0.)
    q=packets[target]
    t,r,factor,raw=uncalibrated(pooled('t'),pooled('chemistry'),y,w,q['t'],q['r'],
                              q['chemistry'],q['chemistry']-q['contrast'])
    difference=q['known'][:,None,:]-r
    normal_loss=.5*abs(difference).sum(2)
    weights=(.05+normal_loss)**-2
    weights/=weights.sum(1,keepdims=True)
    uniform=np.full_like(weights,1/6.)
    def corrected(ratio):
        shares=t+ratio[:,:,None]*difference
        return old.previous.base.project(shares.reshape(-1,6)).reshape(shares.shape)
    updated=corrected(factor)
    def aggregate(shares,weight=weights,include=ALPHA>=0):
        v=weight[:,include]
        v=v/v.sum(1,keepdims=True)
        return np.array([median(row,p) for row,p in zip(shares[:,include],v,strict=True)])
    conditional=[aggregate(t,uniform),aggregate(t),aggregate(corrected(np.ones_like(raw))),
                 aggregate(corrected(raw)),aggregate(updated,uniform),
                 np.sum(updated*weights[:,:,None],axis=1),aggregate(updated,include=ALPHA==0),
                 aggregate(updated,include=ALPHA==1),aggregate(updated)]
    forecasts={name:shares*q['m'][:,None] for name,shares in zip(NAMES[-9:],conditional,strict=True)}
    return forecasts,dict(prior_t=t,prior_r=r,factor=factor,similarity=raw,weights=weights,
                          updated=updated,normal_loss=normal_loss)


def issue(root):
    code={k:digest(REPO/k) for k in CODE}
    require(__debug__ and digest(REPO/PROTO)==PLAN and
            {line[66:]:line[:64] for line in (root/'program.sha256').read_text().splitlines()}==
            {**code,PROTO:PLAN},'Invalid freeze')
    parent=root.parent/'2026-12-21-citrate-1060'
    before=record(parent/'issued.json',PRIOR)
    require(before['code']=={k:code[k] for k in previous.CODE},'1060 program mismatch')
    visible,labels,rows={},{},{}
    for site in SITES:
        visible[site],labels[site],rows[site]=old.load(root,site)
    files={}
    for site in SITES:
        source={s:labels[s] for s in old.sources(site)}
        entry=before['sites'][site]
        require(entry['training']==list(source),'Incorrect historical split')
        with np.load(checked(parent/(site+'_pred.npz'),entry['sha256'])) as f:
            np.testing.assert_equal(f['rows'],rows[site])
            np.testing.assert_equal(f['names'],previous.NAMES)
            earlier=f['pred']
        new,stats=transfer(visible,source,site)
        pred=np.concatenate([earlier,np.stack(list(new.values()))])
        require(pred.min()>=0 and abs(pred.sum(2)-visible[site]['m']).max()<1.e-10,'Invalid issued mass')
        file=root/(site+'_pred.npz')
        with file.open('xb') as f:
            np.savez_compressed(f,pred=pred,rows=rows[site],names=NAMES,**stats)
        files[site]=dict(sha256=digest(file),training=list(source),rows=len(rows[site]),
                         people=len(np.unique(visible[site]['d'])))
    file=root/'issued.json'
    with file.open('x') as out:
        json.dump(dict(study=1072,plan=PLAN,code=code,previous=PRIOR,sites=files,names=NAMES),
                  out,indent=2,allow_nan=False)
    print(digest(file))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())

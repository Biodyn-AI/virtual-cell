"""1060. Blend analytical and empirical predictions by source support."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.distance import cdist

from scripts import citrate1056 as old
from scripts.systems_citrate_joint_parent import digest, require, REPO, SITES
from scripts.systems_citrate_auxiliary_test import checked,record

PLAN='e885980e4cab1af9bf17f11750902f48f4a1506af73bf16fb8a588070634d0fc'
PROTO='docs/citrate1060_plan.md'
CODE=('scripts/citrate1060.py','scripts/citrate1060_score.py','tests/test_citrate1060.py',*old.CODE)
PRIOR='a71d62c15811c574cd049436491a4b9961fd6773b0241cb941dc498b2f66ba07'
CONTROLS=('equal','chemistry','empirical','global','local','no_donor','no_support','no_context')
NAMES=(*old.NAMES,*CONTROLS,'robust1060')
GRID=np.array([(i,j,k,12-i-j-k) for i in range(13) for j in range(13-i)
               for k in range(13-i-j)])/12.


def tv(q):
    return .5*np.abs(q).sum(-1)


def vertices(bank,m):
    def average(keys):
        return np.mean([bank[k] for k in keys],axis=0)
    direct=average(['ridge','rbf','trees'])
    paired=average(['ridge_delta','rbf_delta','nearest','trees_delta','arithmetic',
                    'linear','gaussian','weak','strong','sphere1056'])
    v=np.stack([bank['condensation'],bank['condensation_delta'],direct,paired],axis=1)/m[:,None,None]
    np.testing.assert_allclose(v.sum(2),1.,atol=1.e-10,rtol=0.)
    return v


def crossfit(packets,labels,target):
    """Refit 1056 with each source person's full group removed together."""
    sites=old.sources(target)
    if set(labels)!=set(sites):
        raise ValueError('Receiving outcomes cannot calibrate weights')
    source={key:np.concatenate([packets[s][key] for s in sites]) for key in packets[sites[0]]}
    groups=[]
    folds={}
    offset=0
    for s in sites:
        people,index=np.unique(packets[s]['d'],return_inverse=True)
        groups.append(offset+index)
        folds[s]=index%5
        offset+=len(people)
    source['d']=np.concatenate(groups)
    source['fold']=np.concatenate([folds[s] for s in sites])
    n=len(source['d'])
    v=np.full((n,4,6),np.nan)
    for k in np.unique(source['fold']):
        val=source['fold']==k
        require(not np.intersect1d(source['d'][val],source['d'][~val]).size,'Source person split')
        train={s:{key:x[folds[s]!=k] for key,x in packets[s].items()} for s in sites}
        # Only the validation rows of the source enter the predictor's query slot.
        train[target]={key:source[key][val] for key in packets[sites[0]]}
        y={s:labels[s][folds[s]!=k] for s in sites}
        bank=old.transfer(train,y,target)
        v[val]=vertices(bank,source['m'][val])
    require(np.isfinite(v).all(),'Missing source prediction')
    return dict(d=source['d'],fold=source['fold'],vertices=v,
                features=context(source),truth=np.concatenate([labels[s] for s in sites])/source['m'][:,None])


def context(packet):
    return np.column_stack([packet['t'],packet['r'],np.sqrt(packet['known'])])


def reliability(d,x,z):
    counts=np.equal.outer(d,d).sum(1)
    K=np.exp(-10*cdist(x,x,'sqeuclidean'))
    logk=-10*cdist(z,x,'sqeuclidean')
    k=np.exp(logk)
    a=np.sum(k*np.linalg.solve(K+np.diag(.1*counts),k.T).T,axis=1)
    require(a.min()>=-1.e-10 and a.max()<=1.+1.e-10,'Invalid support')
    weights=np.exp(logk-logk.max(1,keepdims=True))/counts
    return weights/weights.sum(1,keepdims=True),a.clip(0.,1.)


def risk(d,p,regret):
    mu=p@regret
    variability=np.zeros_like(mu)
    for key in np.unique(d):
        group=d==key
        influence=p[:,group]@regret[group]-p[:,group].sum(1,keepdims=True)*mu
        variability+=influence**2
    return mu,np.sqrt(variability)


def choose(support,mu,u,worst):
    return (support[:,None]*(mu+u)+(1.-support[:,None])*worst).argmin(1)


def blend(source,query,bank):
    v=vertices(bank,query['m'])
    u=source['vertices']
    d=source['d']
    actual=source['truth'][:,None]
    regret=tv(GRID@u-actual)-tv(u.mean(1,keepdims=True)-actual)
    worst=tv(GRID@v-v.mean(1,keepdims=True))
    uniform=1./np.equal.outer(d,d).sum(1)
    global_choice=np.argmin(uniform@regret)
    choices={'global':np.full(len(v),global_choice)}
    for full in (False,True):
        def features(x,a):
            if full:
                return np.column_stack([x,np.sqrt(a).reshape(len(x),-1)])/np.sqrt(7.)
            return x/np.sqrt(3.)
        p,support=reliability(d,features(source['features'],u),features(context(query),v))
        mu,uncertainty=risk(d,p,regret)
        choices['robust1060' if full else 'no_context']=choose(support,mu,uncertainty,worst)
    choices['local']=mu.argmin(1)
    choices['no_donor']=choose(support,mu,0.,worst)
    choices['no_support']=(mu+uncertainty).argmin(1)
    raw={'equal':v.mean(1),'chemistry':v[:,:2].mean(1),'empirical':v[:,2:].mean(1)}
    for name,pick in choices.items():
        raw[name]=(v*GRID[pick,:,None]).sum(1)
    output={**bank,**{name:raw[name]*query['m'][:,None] for name in NAMES if name in raw}}
    result=dict(support=support,vertices=v,features=context(query),donors=query['d'],
                m=query['m'],**choices)
    require(tuple(output)==NAMES,'Wrong hybrid field')
    return output,result


def issue(root):
    code={k:digest(REPO/k) for k in CODE}
    require(__debug__ and digest(REPO/PROTO)==PLAN and
            {line[66:]:line[:64] for line in (root/'program.sha256').read_text().splitlines()}==
            {**code,PROTO:PLAN},'Invalid freeze')
    parent=root.parent/'2026-12-21-citrate-1056'
    previous=record(parent/'issued.json',PRIOR)
    require(previous['code']=={k:code[k] for k in old.CODE},'1056 program mismatch')
    visible,labels,rows={},{},{}
    for site in SITES:
        visible[site],labels[site],rows[site]=old.load(root,site)
    files={}
    cv={}
    for site in SITES:
        sites=old.sources(site)
        if sites not in cv:
            cv[sites]=crossfit(visible,{s:labels[s] for s in sites},site)
            file=root/('_'.join(sites)+'_validation.npz')
            with file.open('xb') as f:
                np.savez_compressed(f,**cv[sites])
        entry=previous['sites'][site]
        require(entry['training']==list(sites),'Incorrect historical split')
        with np.load(checked(parent/(site+'_pred.npz'),entry['sha256'])) as f:
            np.testing.assert_equal(f['rows'],rows[site])
            bank=dict(zip(f['names'].tolist(),f['pred'],strict=True))
        forecasts,stats=blend(cv[sites],visible[site],bank)
        pred=np.stack(list(forecasts.values()))
        require(pred.min()>=0 and abs(pred.sum(2)-visible[site]['m']).max()<1.e-10,'Invalid issued mass')
        file=root/(site+'_pred.npz')
        with file.open('xb') as f:
            np.savez_compressed(f,pred=pred,rows=rows[site],names=NAMES,**stats)
        files[site]=dict(sha256=digest(file),training=list(sites),rows=len(rows[site]),
                         people=len(np.unique(visible[site]['d'])),
                         validation=digest(root/('_'.join(sites)+'_validation.npz')))
    file=root/'issued.json'
    with file.open('x') as out:
        json.dump(dict(study=1060,plan=PLAN,code=code,previous=PRIOR,sites=files,names=NAMES),
                  out,indent=2,allow_nan=False)
    print(digest(file))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())

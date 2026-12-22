"""Transfer only the part of an immune-cell correction supported by paired chemistry."""
from pathlib import Path
import json
import sys
import numpy as np
from scripts import citrate1080 as prior
from scripts.citrate1080 import base, parent, checked, record
from scripts import citrate1091_sources as source

PLAN='e64490345dffe963679935cec128b26991c483233fad88819bc93510ebcc4fa1'
AUX='6aefd9a44908a80da7c5860eb8de6d4f7a432c0c72c958b4f7cffbff4539d557'
EARLIER='87b2891b347c84ccdb8f16d6bef020625ab684d7c775986b01fdeb6e348eaa79'
NAMES=['no_kentucky1091','shuffled1091','free1091','simple1091','scaled1091',
       'no_prior1091','no_fit1091','no_blend1091','tails1091']


def tails(p):
    return p[:,1:][:,::-1].cumsum(1)[:,::-1]


def shares(t):
    ordered=np.sort(t.clip(0,1),axis=1)[:,::-1]
    return -np.diff(np.c_[np.ones(len(t)),ordered,np.zeros(len(t))],axis=1)


def limit(a,b,e):
    return np.clip(.5*(a+b)+e,np.minimum(a,b),np.maximum(a,b))


def permutation(part):
    perm=np.arange(len(part))
    rng=np.random.default_rng(1091)
    for k in np.unique(part):
        group=part==k
        perm[group]=rng.permutation(perm[group])
    return perm


def primary(z):
    profiles=[]
    for group in np.split(z,[4,9,15,19,24,30],axis=1):
        p=.02*(group[:,:-1]/group[:,[-1]])**2
        profiles.append(np.c_[np.maximum(0.,1.-p.sum(1)),p])
    return np.column_stack([*profiles[:2],profiles[-1][:,1]])


def proxies(x):
    first=prior.precursor(x[:,:4])
    second=x[:,4:9]
    m=x[:,9]
    scaled=prior.constrained(first,second,m)[0]/m[:,None]
    plain=np.array([np.convolve(a,b)[1:] for a,b in zip(first,second,strict=True)])
    assert np.all(plain.sum(1)>0)
    return tails(plain/plain.sum(1,keepdims=True)),tails(scaled)


def kernel(x,y):
    def features(v):
        return np.sqrt(np.column_stack([v,1-v[:,9]])/3.)
    d=base.distance(features(x),features(y))
    return .5*(np.exp(-d/.04)+np.exp(-d/.4))


def fit_aux(aux):
    x,y,w,part=aux
    w=w*x[:,9]
    w=w/w.sum()
    midpoint=.5*sum(proxies(x))
    rhs=np.column_stack([tails(q)-midpoint for q in (y,y[permutation(part)])])
    system=kernel(x,x)+np.diag(.02/w)
    coef=np.linalg.solve(system,rhs)
    np.testing.assert_allclose(system@coef,rhs,atol=1.e-12)
    return coef


def changes(packet,x,coef):
    t,r=primary(packet['t']),primary(packet['r'])
    a,b=[u-v for u,v in zip(proxies(t),proxies(r),strict=True)]
    immune,shuffled=np.split((kernel(t,x)-kernel(r,x))@coef,2,axis=1)
    bounded=limit(a,b,immune)
    mid=.5*(a+b)
    shifts=[mid,limit(a,b,shuffled),mid+immune,a,b,np.zeros_like(a),bounded]
    return [.5*v for v in shifts],dict(simple=a,scaled=b,immune=immune,bounded=bounded)


def transfer(packets,labels,target,aux,anchor):
    sites=base.sources(target)
    if target not in parent.SITES or set(labels)!=set(sites):
        raise ValueError('Only the other program can provide tissue outcomes')
    q=packets[target]
    train={k:np.concatenate([packets[s][k] for s in sites]) for k in ('t','r','known','m')}
    truth=np.concatenate([labels[s] for s in sites])/train['m'][:,None]
    np.testing.assert_allclose(truth.sum(1),1.,rtol=0.,atol=1.e-9)
    counts=np.concatenate([np.equal.outer(packets[s]['d'],packets[s]['d']).sum(1) for s in sites])
    weights=train['m']/counts
    weights/=weights.sum()
    coef=fit_aux(aux)
    train_priors,_=changes(train,aux[0],coef)
    query_priors,stats=changes(q,aux[0],coef)
    response=tails(truth)-tails(train['known'])
    gram=base.paired(train['t'],train['r'],train['t'],train['r'],'combined')
    cross=base.paired(q['t'],q['r'],train['t'],train['r'],'combined')
    residual=base.ridge(gram,cross,weights,np.column_stack([response-v for v in train_priors]))
    normal=tails(q['known'])
    forecasts=[shares(normal+a+b)*q['m'][:,None] for a,b in
               zip(query_priors,np.split(residual,len(train_priors),1),strict=True)]
    full=forecasts.pop()
    forecasts.append(shares(normal+query_priors[-1])*q['m'][:,None])
    result=[.5*(v+anchor) for v in forecasts]+[full,.5*(full+anchor)]
    return dict(zip(NAMES,result,strict=True)),dict(**stats,coef=coef,residual=residual)


def previous(root,site,rows):
    old=root.parent/'2026-12-21-citrate-1072'
    new=root.parent/'2026-12-22-expansion-1079'/'isotopes'
    bank={}
    for path,pin,file in [(old,prior.PIN,site+'_pred.npz'),(new,EARLIER,site+'.npz')]:
        info=record(path/'issued.json',pin)['sites'][site]
        assert info['training']==list(base.sources(site))
        with np.load(checked(path/file,info['sha256'])) as f:
            np.testing.assert_equal(f['rows'],rows)
            assert not set(f['names']).intersection(bank)
            bank.update(zip(f['names'].tolist(),f['pred'],strict=True))
    assert len(bank)==45 and list(bank)[-1]=='dilution1080'
    return bank


def verify(root,kind,pin):
    if not __debug__:
        raise ValueError('Assertions required')
    source.verify(root,kind+'.sha256',pin)
    for line in (root/(kind+'.sha256')).read_text().splitlines():
        value,rel=line.split('  ',1)
        checked(Path(rel).relative_to('repo'),value)
    checked(Path('docs/citrate1091_plan.md'),PLAN)
    checked(root/'sources.json',AUX)


def issue(root,pin):
    verify(root,'freeze',pin)
    aux=source.collect(root)
    visible,labels,rows={},{},{}
    for site in parent.SITES:
        visible[site],labels[site],rows[site]=base.load(root,site)
    files={}
    for site in parent.SITES:
        training={k:labels[k] for k in base.sources(site)}
        anchor=previous(root,site,rows[site])['calibrate1072']
        bank,stats=transfer(visible,training,site,aux,anchor)
        p=np.stack(list(bank.values()))
        assert p.min()>=0 and np.isfinite(p).all()
        np.testing.assert_allclose(p.sum(2)-visible[site]['m'],0.,rtol=0.,atol=1.e-10)
        file=root/(site+'.npz')
        with file.open('xb') as f:
            np.savez_compressed(f,rows=rows[site],pred=p,names=NAMES,**stats)
        files[site]=dict(training=list(training),file=source.digest(file),rows=len(rows[site]))
    verify(root,'freeze',pin)
    with (root/'issued.json').open('x') as out:
        json.dump(dict(study=1091,plan=PLAN,source=AUX,lock=pin,prior=EARLIER,sites=files),
                  out,indent=2,allow_nan=False)
    print(source.digest(root/'issued.json'))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve(),sys.argv[2])

"""1056. Transfer a paired change in isotope composition between programs."""
from pathlib import Path
import json
import sys
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from scripts import citrate1045 as previous
from scripts.systems_citrate_joint_parent import digest, require, REPO, SITES


PLAN='ab383dcfa964ce335dda2ae6b03cfaf68a43f95f71f29c0f583c89bbc7d8b3c2'
PROTO='docs/citrate1056_plan.md'
CODE=('scripts/citrate1056.py','scripts/citrate1056_score.py',
      'tests/test_citrate1056.py',*previous.CODE)
CONVENTIONAL=('ridge','ridge_delta','rbf','rbf_delta','nearest','trees','trees_delta')
NAMES=('reference','mean','condensation','condensation_delta',*CONVENTIONAL,
       'arithmetic','linear','gaussian','weak','strong','displaced','sphere1056')


def condense(profiles):
    """Uniform removal of one of three positions followed by addition of four."""
    a=.5*(profiles[:,:4]+profiles[:,15:19])
    b=.5*(profiles[:,4:9]+profiles[:,19:24])
    pair=np.stack((a[:,0]+a[:,1]/3,2*(a[:,1]+a[:,2])/3,a[:,3]+a[:,2]/3))
    full=np.zeros((len(a),7))
    for k,q in enumerate(pair):
        full[:,k:k+5]+=q[:,None]*b
    z=full[:,1:]
    total=z.sum(1,keepdims=True)
    return np.divide(z,total,out=np.full_like(z,1./6),where=total>0)


def encode(profiles,m):
    blocks=np.split(profiles,[4,9,15,19,24],axis=1)
    groups=[]
    for a in [b[:,1:] for b in blocks]+[m[:,None]]:
        z=np.column_stack([a,np.full(len(a),.02)])
        groups.append(z/z.sum(1,keepdims=True))
    return np.sqrt(np.column_stack(groups)/7.)


def packet(t,r,m,m0,known,d):
    require(t.shape==r.shape==(len(d),30) and min(t.min(),r.min())>=0,'Profile mismatch')
    require(min(m.min(),m0.min())>0 and known.min()>=0,'Unlabeled citrate')
    np.testing.assert_allclose(known.sum(1),1.,atol=1.e-10,rtol=0.)
    return dict(t=encode(t,m),r=encode(r,m0),m=m,known=known,d=d,
                chemistry=condense(t),contrast=condense(t)-condense(r))


def load(root,site):
    # The existing reader joins the assays. The empty subset drops all site-specific extras.
    sets=previous.sets
    prior=sets.record(root.parent/sets.FOLDER/'issued.json',sets.PREV)
    d,y,rows,designs=sets.aligned(root,site,prior['sites'][site])
    x=previous.prior.unpack(d,designs[()],[])
    v=np.column_stack(x['companions'])
    key=len(d)+x['key']
    mass=1.-x['raw'][:,9]
    visible=packet(v[:len(d)],v[key],mass[:len(d)],mass[key],
                   x['known'][x['key']]/mass[key,None],d)
    return visible,y,rows


def logmap(a,b):
    cosine=np.clip((a*b).sum(1,keepdims=True),-1.,1.)
    angle=np.arccos(cosine)
    scale=np.divide(angle,np.sin(angle),out=np.ones_like(angle),where=angle>0)
    return (b-a*cosine)*scale


def transport(a,b,v):
    return v-(a+b)*(b*v).sum(1,keepdims=True)/(1.+(a*b).sum(1,keepdims=True))


def expmap(a,v):
    tangent=v-a*(a*v).sum(1,keepdims=True)
    theta=np.linalg.norm(tangent,axis=1,keepdims=True)
    q=np.maximum(0.,a*np.cos(theta)+tangent*np.sinc(theta/np.pi))**2
    total=q.sum(1,keepdims=True)
    return np.divide(q,total,out=a*a,where=total>0.)


def distance(x,y):
    return np.maximum(0.,(x*x).sum(1)[:,None]+(y*y).sum(1)[None,:]-2.*x@y.T)


def paired(t,r,u,v,mode):
    def kernel(x,y):
        if mode=='linear':
            return x@y.T
        d=distance(x,y)
        smooth=.5*(np.exp(-d/.04)+np.exp(-d/.4))
        return smooth if mode=='gaussian' else .5*(smooth+x@y.T)
    return kernel(t,u)-kernel(t,v)+kernel(r,v)-kernel(r,u)


def ridge(train,cross,w,target,rho=.02):
    scale=max(1.e-8,w@train.diagonal())
    return cross@np.linalg.solve(train+np.diag(rho*scale/w),target)


def sources(target):
    return ('Texas','Kidney') if target=='Michigan' else ('Michigan',)


def transfer(packets,labels,target):
    """Only the opposite program's six-channel tumor outcomes may enter this routine."""
    sites=sources(target)
    if target not in SITES or set(labels)!=set(sites):
        raise ValueError('Expected tumor labels from the other program alone')
    train={k:np.concatenate([packets[s][k] for s in sites]) for k in packets[target]}
    test=packets[target]
    # Count people within each source panel to avoid accidental collisions in donor codes.
    counts=np.concatenate([np.equal.outer(packets[s]['d'],packets[s]['d']).sum(1) for s in sites])
    w=train['m']/counts
    w/=w.sum()
    y=np.concatenate([labels[s] for s in sites])/train['m'][:,None]
    np.testing.assert_allclose(y.sum(1),1.,atol=1.e-9,rtol=0.)
    z=test['known']
    delta=y-train['known']
    out=dict(reference=z,mean=np.broadcast_to(w@y,z.shape),
             condensation=test['chemistry'],condensation_delta=z+test['contrast'])
    def joint(p):
        return np.column_stack((p['t'],p['r'],np.sqrt(p['known'])))/np.sqrt(3.)
    x,q=joint(train),joint(test)
    for name,kernel in [('ridge',lambda a,b:1.+a@b.T),('rbf',lambda a,b:np.exp(-distance(a,b)/.1))]:
        direct,change=np.split(ridge(kernel(x,x),kernel(q,x),w,np.column_stack([y,delta])),2,axis=1)
        out[name],out[name+'_delta']=direct,z+change
    near=np.argsort(distance(q,x),axis=1,kind='stable')[:,:5]
    weights=w[near]/w[near].sum(1,keepdims=True)
    out['nearest']=z+(weights[:,:,None]*delta[near]).sum(1)
    for name,response in [('trees',y),('trees_delta',delta)]:
        reg=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=2,max_features=1.,
                                random_state=1056,n_jobs=1)
        out[name]=reg.fit(x,response,sample_weight=w).predict(q)+(0 if name=='trees' else z)
    a=np.sqrt(train['known'])
    b=np.sqrt(z)
    pole=np.full((1,6),1/np.sqrt(6.))
    tangent=transport(a,pole,logmap(a,np.sqrt(y)))
    for mode in ('linear','gaussian','mixed'):
        gram=paired(train['t'],train['r'],train['t'],train['r'],mode)
        cross=paired(test['t'],test['r'],train['t'],train['r'],mode)
        variations=[(mode,.02)] if mode!='mixed' else [
            ('weak',.002),('strong',.2),('displaced',.02),('sphere1056',.02)]
        if mode=='mixed':
            out['arithmetic']=z+ridge(gram,cross,w,delta)
        for key,rho in variations:
            response=np.roll(tangent,1,axis=0) if key=='displaced' else tangent
            effect=ridge(gram,cross,w,response,rho)
            out[key]=expmap(b,transport(pole,b,effect))
    require(set(out)==set(NAMES),'Incomplete forecast bank')
    return {k:test['m'][:,None]*previous.base.project(out[k]) for k in NAMES}


def issue(root):
    code={k:digest(REPO/k) for k in CODE}
    require(__debug__ and digest(REPO/PROTO)==PLAN and
            {line[66:]:line[:64] for line in (root/'program.sha256').read_text().splitlines()}==
            {**code,PROTO:PLAN},'Invalid freeze')
    visible,labels,rows={},{},{}
    for site in SITES:
        visible[site],labels[site],rows[site]=load(root,site)
    files={}
    for site in SITES:
        source={k:labels[k] for k in sources(site)}
        bank=transfer(visible,source,site)
        pred=np.stack(list(bank.values()))
        require(pred.min()>=0 and abs(pred.sum(2)-visible[site]['m']).max()<1.e-10,'Invalid mass')
        file=root/(site+'_pred.npz')
        with file.open('xb') as f:
            np.savez_compressed(f,pred=pred,rows=rows[site],names=NAMES)
        files[site]=dict(sha256=digest(file),training=list(source),rows=len(rows[site]),
                         people=len(np.unique(visible[site]['d'])))
    file=root/'issued.json'
    with file.open('x') as out:
        json.dump(dict(study=1056,plan=PLAN,code=code,sites=files,names=NAMES),out,indent=2,allow_nan=False)
    print(digest(file))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())

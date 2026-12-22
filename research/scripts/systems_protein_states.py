"""Study 883. Independent background and activity intensities on five observed channels."""
from itertools import product

import numpy as np
from scipy.stats import rankdata

from scripts import systems_protein_adaptive as adaptive

BITS=np.asarray(list(product((0.,1.),repeat=5)))
DIRECT=np.r_[0:176,181]
MODES=('separate','linked','constant')
METHODS=('states_joint','states_linked','states_constant','states_no_cd4','states_no_reference',
         'states_none','states_raw','states_ridge','states_raw_ridge')


def select(bank,prior):
    """No entry depending on a historical training query may become an input."""
    if bank.shape[0]!=218 or prior.shape!=(8,6,80) or prior[5].any():
        raise ValueError('Ineligible prior adjustment or method bank')
    direct=bank[DIRECT]
    if not np.isfinite(direct).all():
        raise ValueError('Missing signed direct estimate')
    return direct


def grid(mode,b,u):
    levels=(.4,1.,2.)
    weights=(.25,.60,.15)
    if mode=='separate':
        points=[(a,s,wa*ws) for a,wa in zip(levels,weights) for s,ws in zip(levels,weights)]
    elif mode in MODES:
        points=[(s if mode=='linked' else 1.,s,w) for s,w in zip(levels,weights)]
    else:
        raise ValueError('Unknown mode')
    a,s,w=np.tile(points,(len(BITS),1)).T
    ids=np.repeat(np.arange(len(BITS)),len(points))
    exposure=s[:,None]*BITS[ids]
    background=a[:,None]*b
    signal=exposure*u
    rates=background+signal
    total=rates.sum(1)
    return dict(a=a,s=s,weights=w,ids=ids,background=background,signal=signal,exposure=exposure,
                log=np.log(rates).T.copy(),total=total,empty=np.exp(-total),fraction=signal/rates)


def posterior(x,pattern,model):
    """Conditional cell probabilities and expected rejected zero rows per state."""
    prior=pattern[model['ids']]*model['weights']
    empty=prior*model['empty']
    survive=1.-empty.sum()
    if not 0<survive<=1:
        raise ArithmeticError('Zero visible mass')
    z=x@model['log']
    z+=np.log(prior)-model['total']
    peak=z.max(1,keepdims=True)
    z-=peak
    np.exp(z,out=z)
    denom=z.sum(1,keepdims=True)
    z/=denom
    ll=peak.sum()+np.log(denom).sum()-len(x)*np.log(survive)
    return z,len(x)*empty/survive,ll


def step(xs,model,priors):
    counts=np.zeros_like(model['background'])
    exposure=np.zeros(len(counts))
    out=[]
    for x,w in zip(xs,priors,strict=True):
        p,empty,_=posterior(x,w,model)
        mass=p.sum(0)+empty
        counts+=p.T@x
        exposure+=mass
        freq=np.bincount(model['ids'],weights=mass)+.25
        out.append(freq/freq.sum())
    # Additive Poisson rates split each observed molecule in expectation.
    frac=model['fraction']
    b=(np.sum(counts*(1-frac),0)+.01)/(exposure@model['a']+.01)
    u=(np.sum(counts*frac,0)+.01)/(exposure@model['exposure']+.01)
    return b,u,np.array(out)


def activity(xs,mode):
    low,high=np.quantile(np.concatenate(xs),[.2,.85],axis=0)
    b=np.maximum(low,.02)
    u=np.maximum(high-b,.1)
    priors=np.full((len(xs),32),1/32.)
    for _ in range(16):
        b,u,priors=step(xs,grid(mode,b,u),priors)
    model=grid(mode,b,u)
    h=BITS[model['ids']]
    terms=np.column_stack([h,model['a'],model['s'],model['fraction'],h[:,[0]]*h[:,1:]])
    rows=[]
    empty=[]
    ll=[]
    for x,w in zip(xs,priors,strict=True):
        p,discard,score=posterior(x,w,model)
        if np.max(abs(p.sum(1)-1))>1.e-12 or p.min()<0:
            raise ArithmeticError('Incorrect posterior mass')
        m=p@terms
        rows.append(np.column_stack([m,m[:,:5]*(1-m[:,:5])]))
        empty.append(discard.sum()/(len(x)+discard.sum()))
        ll.append(score)
    return rows,dict(b=b.tolist(),u=u.tolist(),priors=priors.tolist(),empty=empty,log_score=ll)


def raw(x):
    total=x.sum(1)
    log=np.log1p(x)
    return np.column_stack([log,np.log1p(total),(x==0).mean(1),x/total[:,None],
                            log[:,[0]]*log[:,1:],x==0])


def represent(rows,targets):
    # First center over the common visible scale. Then center within the
    # matched or missing rank set, so that the shift has zero mean.
    centered=[]
    for x in rows:
        z=np.clip((x-x.mean(0))/np.maximum(.08,x.std(0)),-4.,4.)
        centered.append((z[:128]-z[:128].mean(0),z[128:]-z[128:].mean(0)))
    def fit(x,y,penalty):
        return np.linalg.solve(x.T@x+penalty*np.eye(x.shape[1]),x.T@y)
    common=fit(np.vstack([r for r,q in centered]),np.vstack(targets),80.)
    return [np.column_stack([q,q@common,q@fit(r,y,48.)])
            for (r,q),y in zip(centered,targets,strict=True)]


def views(xs,refs):
    if (not xs or len(refs)!=len(xs) or any(x.ndim!=2 or len(x)<=128 or x.shape[1]!=5
            or x.dtype.kind not in 'ui' or x.min()<0 or x.sum(1).min()==0 for x in xs)
            or any(t.shape!=(128,6) or t.dtype.kind not in 'ui' or t.min()<0 for t in refs)):
        raise ValueError('Invalid visible rows or reference panel')
    xs=[x.astype(float) for x in xs]
    targets=[(rankdata(y,axis=0)-64.5)/127. for y in refs]
    columns=[]
    diagnostics={}
    for mode in MODES:
        rows,diagnostics[mode]=activity(xs,mode)
        columns.append(represent(rows,targets))
    columns.append(represent([raw(x) for x in xs],targets))
    return [np.stack(parts,axis=1) for parts in zip(*columns,strict=True)],diagnostics


def groups():
    complete=list(range(65))
    linked=list(range(65,130))
    constant=list(range(130,195))
    raw_features=list(range(195,260))
    return dict(zip(METHODS,(complete,linked,constant,complete[:42]+complete[63:],
                    complete[:63],[],raw_features,complete,raw_features),strict=True))


def design(x,p,names):
    """Features of the visible posterior shared over markers and specific to CD4."""
    if x.shape!=(p.shape[1],4,33) or len(p)!=len(names) or len(names)!=177:
        raise ValueError('Misaligned or contaminated inputs')
    a=adaptive.anchor(names,p)
    other=('cohort_tabicl_tied','cohort_dpt_adjusted','regret_local')
    difference=p[[names.index(k) for k in other]].mean(0)-.5-a
    cd4=np.zeros(6)
    cd4[0]=.12
    blocks=[]
    for h in x.transpose(1,0,2):
        z=h[:,:21,None]
        for direction in (a,3.*difference,cd4[None,:]):
            blocks.append((z*direction[:,None,:]).transpose(0,2,1))
        blocks.extend([h[:,21:27,None],h[:,27:,None]])
    matrix=np.concatenate(blocks,axis=2)
    return matrix-matrix.mean(0)


def fit(products,denom,names):
    n=len(names)
    if products.shape!=(4,437,437) or n!=177 or min(denom)<=0.:
        raise ValueError('Wrong number of active ingredients or training sites')
    g=products/denom[:,None,None]
    weights=np.zeros((len(METHODS),g.shape[1]))
    checks={}
    for i,(name,active) in enumerate(groups().items()):
        keep=np.r_[np.arange(n),n+np.asarray(active,dtype=int)]
        sub=g[:,keep,:][:,:,keep]
        if i<7:
            w,checks[name]=adaptive.profile(sub,n,True)
        else:
            anchor=np.zeros(len(keep))
            anchor[[names.index(k) for k in adaptive.ANCHOR]]=.25
            w=adaptive.ridge(sub,n,anchor)
        weights[i,keep]=w
    if np.max(abs(weights[:,:n].sum(1)-1))>1.e-10:
        raise ArithmeticError('Invalid ensemble weight')
    return weights,checks

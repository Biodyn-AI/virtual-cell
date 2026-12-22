"""Nested rank correction from paired reference residuals and visible profiles."""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from scripts.repeat_five_simplex import simplex
from scripts.repeat_percentile_projection import project

ANCHOR=('sweep_direct','schedule_direct','cumulative_direct','regret_local')
FAMILIES=(('cohort_tabicl_tied','cohort_dpt_adjusted'),
          ('conditional_no_y','conditional_linear','conditional'),
          ('diversity_no_lab','diversity_no_marker','schedule'),
          ('transport_joint','transport_broken','transport_unpriced'),
          ('regret_joint','regret_mean','regret_shared'),
          ('sweep_uniform','path_384','rerank_long'))
METHODS=('adaptive_joint','adaptive_no_person','adaptive_no_peers','adaptive_shuffled',
         'adaptive_linear','adaptive_context','adaptive_mean','adaptive_ridge','adaptive_kernel')
WIDTHS=(.45,1.2)
PENALTY=.035


def anchor(names,p):
    return p[[names.index(k) for k in ANCHOR]].mean(0)-.5


def kernel(d,h):
    return np.exp(np.maximum(-50.,-.5*d/h**2))


def backward(q,x,a,h):
    """Average direct estimates over queries at each reference cell."""
    k=kernel(cdist(x,q,'sqeuclidean'),h)
    return (k@a)/k.sum(1,keepdims=True)


def forward(weights,residual,penalty):
    mass=weights.sum(1,keepdims=True)
    return (weights@residual)/(mass+penalty),mass[:,0]/(mass[:,0]+penalty)


def prepare(visible,y,a):
    """Only the 128 paired responses are eligible. No query truth or fit weights."""
    if (y.shape!=(128,6) or y.dtype.kind not in 'ui' or visible.shape!=(128+len(a),5)
            or a.shape!=(len(a),6) or y.min()<0 or visible.min()<0 or not np.isfinite(a).all()):
        raise ValueError('Malformed reference or visible panel')
    logged=np.log1p(visible.astype(float))
    norm=(logged-logged.mean(0))/np.maximum(.3,logged.std(0))
    x,q=norm[:128],norm[128:]
    measured=(rankdata(y,axis=0)-64.5)/127.
    tied=12*((measured*127/128)**2).mean(0)-.75
    depth=np.log1p(visible[128:].sum(1).astype(float))
    depth=np.clip((depth-depth.mean())/max(.30,depth.std()),-2.,2.)
    level=np.tanh((np.median(np.log1p(visible[:128].sum(1)))-4.)/2.)
    bank=[]
    cross=[]
    for h in WIDTHS:
        mapped=backward(q,x,a,h)
        discrepancy=np.column_stack([measured-mapped,np.roll(measured,1,axis=0)-mapped])
        discrepancy-=discrepancy.mean(0)
        bank.append(discrepancy)
        cross.append(12*mapped.T@discrepancy/128)
    return dict(x=x,q=q,anchor=a,depth=depth,tie=tied,level=level,zeros=(visible[128:]==0).mean(1),
                residual=np.array(bank),cross=np.array(cross))


def design(entries,subject,names,p):
    """The real and shifted feature groups share the same visible geometry."""
    if (len(entries)<2 or p.shape!=(len(names),len(entries[subject]['q']),6)
            or not np.isfinite(p).all()):
        raise ValueError('Misaligned or isolated participant')
    person=entries[subject]
    a=person['anchor']
    depth=person['depth'][:,None]
    differences=np.stack([p[[names.index(k) for k in group]].mean(0)-.5-a for group in FAMILIES],axis=2)
    directions=np.concatenate([a[:,:,None],differences],axis=2)
    variation=np.minimum(2.,30*np.std(differences,axis=2))
    blocks=[]
    groups={}
    def append(block,name):
        start=len(blocks)
        blocks.extend(block)
        groups[name]=list(range(start,len(blocks)))
    append([d*v for v in (4*a,depth,person['zeros'][:,None],variation)
            for d in directions.transpose(2,0,1)],'global')
    append([d*v for v in (person['tie'],person['level']) for d in directions.transpose(2,0,1)],'person')
    for origin,items,penalty in (('self',[person],2.),('peers',entries[:subject]+entries[subject+1:],32.)):
        dist=cdist(person['q'],np.vstack([b['x'] for b in items]),'sqeuclidean')
        for j,h in enumerate(WIDTHS):
            smooth,mass=forward(kernel(dist,h),np.vstack([b['residual'][j] for b in items]),penalty)
            directed=a@np.mean([b['cross'][j] for b in items],axis=0)
            for k,mode in enumerate(('true','shift')):
                e=smooth[:,6*k:6*k+6]
                linear=[e,directed[:,6*k:6*k+6]]
                extra=[e*depth,e*4*a,e*variation,
                       mass[:,None]*differences[:,:,0],mass[:,None]*differences[:,:,1]]
                append(linear+extra,(origin,mode,j))
    common=groups['global']
    personal=common+groups['person']
    def choices(personalized=True,peers=True,shift=False,linear=False):
        selected=personal.copy() if personalized else common.copy()
        for where,keep in (('self',personalized),('peers',peers)):
            if keep:
                for j in range(len(WIDTHS)):
                    ids=groups[where,'shift' if shift else 'true',j]
                    selected+=ids[:2] if linear else ids
        return selected
    genuine=choices()
    z=np.stack(blocks,axis=2)
    z-=z.mean(0)
    # A fixed random Fourier expansion gives the nonlinear comparison access
    # to every genuine residual feature without estimating kernel bandwidth.
    rng=np.random.default_rng(875)
    f=z[:,:,genuine]
    frequency=rng.normal(size=(len(genuine),96))/(.045*np.sqrt(len(genuine)))
    fourier=.04*np.cos(f@frequency+rng.uniform(0.,2*np.pi,size=96))
    fourier-=fourier.mean(0)
    expanded=genuine+list(range(z.shape[2],z.shape[2]+96))
    groups=[genuine,choices(False),choices(peers=False),choices(shift=True),choices(linear=True),
            personal,genuine,genuine,expanded]
    return np.concatenate([z,fourier],axis=2),dict(zip(METHODS,groups,strict=True))


def profile(g,n,robust):
    """Joint simplex and signed ridge fit via a profiled quadratic dual.

    Eliminate the correction for a proposed site mixture. The reduced
    quadratic is convex. Minimizing its tangent at a simplex vertex gives
    a lower bound for the weighted loss, hence also for the worst loss.
    """
    s,d,_=g.shape
    if n>d or n<1 or g.shape!=(s,d,d) or not np.isfinite(g).all():
        raise ValueError('Invalid error product shape')
    best=None
    def objective(raw,scale):
        nonlocal best
        alpha=raw.clip(min=0.)
        alpha/=alpha.sum()
        q=np.tensordot(alpha,g,axes=1)
        if d>n:
            t=np.linalg.solve(q[n:,n:]+PENALTY*np.eye(d-n),q[n:,:n])
            reduced=q[:n,:n]-q[:n,n:]@t
        else:
            t=np.empty((0,n))
            reduced=q
        w,_=simplex((reduced+reduced.T)/2+np.eye(n)*1.e-10)
        weights=np.r_[w,-t@w]
        costs=(g@weights)@weights+PENALTY*np.sum(weights[n:]**2)
        upper=float(costs.max() if robust else costs.mean())
        gradient=reduced@w
        residual=(q@weights)[n:]+PENALTY*weights[n:]
        if np.linalg.norm(residual)>1.e-10:
            raise ArithmeticError('Unverified ridge elimination')
        lower=float(2*gradient.min()-w@gradient-2.e-10)
        if best is None or upper-lower<best[1]['upper']-best[1]['lower']:
            best=weights,dict(upper=upper,lower=lower,dual=alpha.tolist(),costs=costs.tolist(),
                              ridge_error=float(np.linalg.norm(residual)))
        slope=(1-costs)*scale
        return float(raw@slope),slope
    start=np.full(s,1./s)
    if robust:
        equality=dict(type='eq',fun=lambda a:a.sum()-1,jac=lambda a:np.ones_like(a))
        for scale in (100.,1.,1000.):
            minimize(objective,start,args=(scale,),jac=True,method='SLSQP',bounds=[(0.,1.)]*s,
                     constraints=equality,options=dict(ftol=1.e-14,maxiter=200))
            if best[1]['upper']-best[1]['lower']<1.e-8:
                break
            start=np.array(best[1]['dual'])
    else:
        objective(start,1.)
    if not 0<=best[1]['upper']-best[1]['lower']<1.e-7:
        raise ArithmeticError('Uncertified nested objective')
    return best


def ridge(g,n,anchor_weights):
    """Ordinary ridge on the n deviations from the fixed anchor and all extra columns."""
    transform=np.eye(g.shape[1])
    transform[:,:n]-=anchor_weights[:,None]
    q=g.mean(0)
    raw=np.linalg.solve(transform.T@q@transform+PENALTY*np.eye(len(q)),
                        -transform.T@q@anchor_weights)
    return anchor_weights+transform@raw


def moments(p,z,y):
    # All model and discrepancy inputs have already been constructed.
    x=np.concatenate([(p-y).transpose(1,2,0),z],axis=2).reshape(y.size,-1)
    return x.T@x/len(x)


def fit(products,groups,names,denominators):
    if len(products)!=4 or products.shape[1]!=products.shape[2] or len(names)!=215:
        raise ValueError('Wrong four cohort design')
    n=len(names)
    g=products/denominators[:,None,None]
    weights=np.zeros((len(METHODS),g.shape[1]))
    checks={}
    for i,k in enumerate(METHODS):
        ids=np.r_[np.arange(n),n+np.asarray(groups[k])]
        block=g[:,ids,:][:,:,ids]
        if i<7:
            w,checks[k]=profile(block,n,k!='adaptive_mean')
        else:
            a=np.zeros(len(ids))
            a[[names.index(name) for name in ANCHOR]]=.25
            w=ridge(block,n,a)
        weights[i,ids]=w
    if np.max(abs(weights[:,:n].sum(1)-1))>1.e-10:
        raise ArithmeticError('Invalid total forecast weight')
    return weights,checks


def predict(p,z,w):
    n=len(p)
    raw=w[:,:n]@p.reshape(n,-1)+w[:,n:]@z.reshape(-1,z.shape[2]).T
    return np.stack([project(m) for m in raw.reshape(len(w),len(z),6)])

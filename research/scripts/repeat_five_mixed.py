"""Learn shared and participant-specific cumulative protein relationships."""
from itertools import product

import numpy as np
from scipy.spatial.distance import cdist

from scripts.repeat_five_component import project
from scripts.repeat_five_simplex import simplex
from scripts.repeat_surface_score import GRID, WIDTHS

PENALTIES = tuple(product((2,16,128),(4,40,400)))
METHODS = tuple(f'mixed_{a}_{s}' for a,s in PENALTIES) + (
    'mixed_common','mixed_linear','mixed_pooled','mixed_separate',
    'mixed_rotated','mixed_retained','mixed_joint')


def design(visible):
    """Build the same nonlinear basis for every participant from visible rows only."""
    if (visible.shape!=(len(visible),128,5) or len(visible)<2 or not np.isfinite(visible).all()):
        raise ValueError('Expected 128 standardized visible profiles per participant')
    rows=visible.reshape(-1,5)
    points=rows[np.random.default_rng(536).choice(len(rows),64,replace=False)]
    def kernel(x):
        return np.exp(-cdist(x,points,'sqeuclidean')/4.)
    gram=kernel(points)+1.e-4*np.eye(64)
    values,vectors=np.linalg.eigh(gram)
    transform=(vectors/np.sqrt(values))@vectors.T
    gap=float(abs(transform@gram@transform-np.eye(64)).max())
    if not gap<1.e-8:
        raise ArithmeticError('Unstable landmark factor')
    features=np.column_stack([rows/np.sqrt(5.),kernel(rows)@transform]).reshape(len(visible),128,-1)
    centered=features-features.mean(axis=1,keepdims=True)
    return np.concatenate([np.ones((len(visible),128,1)),centered],axis=-1),gap


def fit(x,y,a,s,local=False):
    """Solve the block normal equations and get exact deletion errors for fixed penalties."""
    d=x.shape[2]
    xt=x.transpose(0,2,1)
    penalty=np.diag(np.r_[float(a),np.full(d-1,s)])
    normal=xt@x+penalty
    target=xt@y
    inverse=np.linalg.inv(normal)
    coef=inverse@target
    leverage=np.sum((x@inverse)*x,axis=-1)
    rhs=target
    gap=0.
    if not local:
        # Eliminate personal coefficients. The common fit still contributes to
        # the influence of a row on its own prediction, through the Schur term.
        transfer=inverse@penalty
        ridge=np.diag(np.r_[0.,np.full(d-1,2.)])
        schur=ridge+np.sum(penalty-penalty@transfer,axis=0)
        shared_inverse=np.linalg.inv(schur)
        common=shared_inverse@(penalty@coef.sum(0))
        coef+=transfer@common
        linked=x@transfer
        leverage+=np.sum((linked@shared_inverse)*linked,axis=-1)
        rhs=target+penalty@common
        gap=abs(ridge@common+penalty@(common-coef).sum(0)).max()
    gap=float(max(gap,abs(normal@coef-rhs).max()))
    if not (gap<1.e-8 and leverage.min()>=-1.e-12 and leverage.max()<1.):
        raise ArithmeticError('Unstable penalized regression')
    return coef,(x@coef-y)/(1.-leverage[:,:,None]),gap


def _mix(x,y,local,verify):
    coefficients=[]
    weighted=[]
    gap=0.
    for a,s in PENALTIES:
        coef,residual,err=fit(x,y,a,s,local)
        gap=max(gap,err)
        if verify and (a,s)==(16,40):
            # Zeroing the design row removes it from the normal equations.
            for i,j in [(0,0),(-1,-1)]:
                omitted=x.copy()
                omitted[i,j]=0.
                other,_,err=fit(omitted,y,a,s,local)
                gap=max(gap,err,abs(x[i,j]@other[i]-y[i,j]-residual[i,j]).max())
        coefficients.append(coef)
        weighted.append(residual.reshape(-1,6,64)*np.sqrt(WIDTHS))
    errors=np.stack(weighted,axis=1).transpose(2,1,0,3).reshape(6,9,-1)
    grams=(errors@errors.transpose(0,2,1))/(len(x)*x.shape[1])
    fits=[simplex(g+1.e-5*np.eye(9)) for g in [*grams,grams.mean(0)]]
    gap=max(gap,max(err for _,err in fits))
    weights=np.stack([w for w,_ in fits])
    panel=np.stack(coefficients).reshape(9,len(x),x.shape[2],6,64)
    mixed=np.einsum('ma,aipmk->ipmk',weights[:-1],panel)
    return panel,mixed,weights[-1],float(gap)


def predict(x,y,idx,verify=False):
    """Share a marginal forecast across the 32 visible profiles of each test group."""
    n=len(x)
    if (n<2 or x.shape!=(n,128,70) or y.shape!=(n,128,6) or idx.shape!=(n,32)
            or idx.dtype.kind not in 'ui' or idx.min()<0 or idx.max()>=128
            or np.diff(np.sort(idx,axis=1),axis=1).min()==0):
        raise ValueError('Expected 32 distinct held rows for each participant')
    keep=np.ones((n,128),dtype=bool)
    keep[np.arange(n)[:,None],idx]=False
    train=x[keep].reshape(n,96,-1)
    held=x[~keep].reshape(n,32,-1).mean(1)
    response=(y[keep,:,None]<=GRID[:-1]).reshape(n,96,-1).astype(float)
    models,mixed,weights,gap=_mix(train,response,False,verify)
    _,linear,_,linear_gap=_mix(train[:,:,:6],response,False,verify)
    _,separate,_,local_gap=_mix(train,response,True,verify)
    inputs=train.reshape(n*96,-1)
    ridge=np.diag(np.r_[0.,np.full(x.shape[-1]-1,2.)])
    pooled=np.linalg.solve(inputs.T@inputs+ridge,inputs.T@response.reshape(n*96,-1))
    fixed=np.einsum('ip,aipmk->aimk',held,models)
    def mean(z,b):
        return np.einsum('ip,ipmk->imk',z,b)
    raw=np.stack([*fixed,np.einsum('a,aimk->imk',weights,fixed),mean(held[:,:6],linear),
                  (held@pooled).reshape(n,6,64),mean(held,separate),
                  mean(np.roll(held,-1,axis=0),mixed),mean(train.mean(1),mixed),mean(held,mixed)],axis=1)
    cdf,err=project(raw.reshape(-1,64))
    gap=max(gap,linear_gap,local_gap,err)
    if not gap<1.e-8:
        raise ArithmeticError('Deletion or projection check failed')
    return cdf.reshape(raw.shape),gap


def decision(reports):
    output={}
    for key,controls in [('advance',['full']),('partial_pooling',['mixed_pooled','mixed_separate']),
                         ('nonlinear',['mixed_linear'])]:
        checks=controls+(['full_65536'] if key=='advance' else [])
        sites=[site for site,r in reports.items() if all(
            k in r and r[k]['interval97_5'][0]>0 and min(r[k]['leave_one_gain'])>0 for k in checks)]
        output[key+'_sites']=sites
        output[key]=len(sites)>=2 and all(r[k]['interval97_5'][1]>=0 for r in reports.values() for k in controls)
    return output

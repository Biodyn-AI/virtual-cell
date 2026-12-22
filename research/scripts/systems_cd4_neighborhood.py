"""908. Hierarchical Gaussian regression on within-laboratory reference ranks."""
from dataclasses import dataclass
import sys
import time

import numpy as np
from scipy.linalg import block_diag,cho_factor,cho_solve
from scipy.optimize import minimize
from scipy.special import ndtri

from scripts import systems_protein_cd8_inputs as inputs
from scripts.repeat_percentile_projection import project

ROOT=inputs.BASE/'2026-12-19-systems-cd4-neighborhood'
MODES=('pooled','additive','no_loading','fixed','full')
NAMES=['neighborhood908/'+m for m in MODES[:-1]]+['neighborhood908']
COLUMNS=['CD3','CD25','CD27','CD127','CD279','CD8']
GROUPS=COLUMNS+['CD3_CD8','products','loading','personal_core','personal_others',
                'personal_product','personal_loading']
INITIAL=np.array([.32,.04,.05,.06,.03,.35,.08,.07,.15,.03,.025,.02,.025])
PRIOR_SD=1.8


def read_site(site):
    """Use only the original signed reference and measured CD8 packets.

    In particular, never fetch a prior prediction or the historical query-label
    archive. The CD8 study's extra-measurement file is read by field.
    """
    inputs.check(site in inputs.SITES,'Unknown laboratory')
    people=inputs.manifest()[site]
    supplied=inputs.PREV/'inputs'
    receipt=inputs.read(supplied/'issued.json',inputs.INPUT)
    file=site+'_CD8.npz'
    with np.load(inputs.checked(supplied/file,receipt['files'][file])) as f:
        inputs.check(str(f['marker'])=='CD8','Wrong marker')
        ids,ends,measured=f['ids'],f['ends'],f['extra']
    reference=[]
    target=[]
    queries=[]
    start=0
    for (key,pin),end in zip(people.items(),ends,strict=True):
        with np.load(inputs.checked(inputs.BANK/'inputs'/(key+'.npz'),pin)) as f:
            np.testing.assert_array_equal(f['ids'],ids[start:end])
            inputs.check(not np.intersect1d(f['reference_ids'],f['ids']).size,'Duplicate cell')
            reference.append(np.column_stack([f['x'],f['y'][:,1]]))
            target.append(f['y'][:,0])
            queries.append(np.column_stack([f['query'],measured[start:end]]))
        start=end
    inputs.check(start==len(ids)==len(measured) and np.shape(target)==(len(people),128),
                 'Missing reference or query')
    return np.stack(reference),np.stack(target),queries,ids,ends


def standard(z):
    return ((z-z.mean(0))/z.std(0).clip(.25)).clip(-4.,4.)


def bumps(v):
    knots=np.arange(-2,3,dtype=float)
    return np.exp(-.5*((v[:,None]-knots)/.72)**2)


def tensor(a,b):
    return (a[:,:,None]*b[:,None,:]).reshape(len(a),-1)


def components(cells,global_z):
    logs=np.log1p(cells.astype(float))
    z=standard(logs)
    u=ndtri(inputs.ranks(cells)).clip(-4.,4.)
    groups=[]
    compact=[]
    for j in range(6):
        t,c,w=z[:,j],u[:,j],global_z[:,j]
        groups.append(np.column_stack([t,c,w,cells[:,j]==0,bumps(t),bumps(c),bumps(w)]))
        compact.append(np.column_stack([t,c,np.exp(-.5*t*t)]))
    def rich(j):
        return np.column_stack([compact[j][:,:2],bumps(z[:,j])[:,1:4]])
    core=tensor(rich(0),rich(5))
    other=np.column_stack([tensor(compact[i],compact[j]) for i in range(6)
                           for j in range(i+1,6) if (i,j)!=(0,5)])
    background=logs[:,1:5].mean(1)
    contrasts=standard(np.column_stack([background,logs[:,0]-background,logs[:,5]-background,
                                       logs[:,0]-logs[:,5]]))
    loading=np.column_stack([np.column_stack([v,bumps(v)]) for v in contrasts.T])
    local=[np.column_stack([v,bumps(v)[:,[1,3]]]) for v in contrasts.T]
    groups.extend([core,other,np.column_stack([loading,tensor(local[1],local[2])]),
                   np.column_stack([compact[0],compact[5]]),np.column_stack(compact[1:5]),
                   tensor(compact[0],compact[5]),np.column_stack(local)])
    return groups


def design(x,q):
    blocks=[np.vstack([a,v]) for a,v in zip(x,q,strict=True)]
    scale=standard(np.log1p(np.vstack(blocks).astype(float)))
    ends=np.cumsum(list(map(len,blocks)))
    per_person=[components(a,z) for a,z in zip(blocks,np.split(scale,ends[:-1]),strict=True)]
    groups=[]
    n=x.shape[1]
    for items in zip(*per_person,strict=True):
        centered=[v-v[:n].mean(0) for v in items]
        train=np.stack([v[:n] for v in centered])
        den=max(.2,np.sqrt(np.mean(np.sum(train**2,axis=2))))
        groups.append((train/den,[v[n:]/den for v in centered]))
    return groups


@dataclass
class Model:
    X: np.ndarray
    Z: np.ndarray
    queries: list
    y: np.ndarray
    initial: np.ndarray
    labels: list
    shared: np.ndarray
    personal: np.ndarray


def prepare(maps,y,mode):
    if mode not in MODES:
        raise ValueError('Unknown model')
    keep=list(range(len(GROUPS)))
    if mode=='pooled':
        keep=keep[:9]
    elif mode=='additive':
        keep=keep[:6]+[9,10]
    elif mode=='no_loading':
        keep=[i for i in keep if i not in (8,12)]
    def assemble(personal):
        slots=[i for i in keep if (i>=9)==personal]
        if not slots:
            return maps[0][0][:,:,:0],[v[:,:0] for v in maps[0][1]],np.empty(0,dtype=int)
        train=np.concatenate([maps[i][0] for i in slots],axis=2)
        query=[np.column_stack([maps[i][1][j] for i in slots]) for j in range(len(y))]
        groups=np.repeat([keep.index(i) for i in slots],[maps[i][0].shape[2] for i in slots])
        return train,query,groups
    x,u,shared=assemble(False)
    z,v,personal=assemble(True)
    n=y.shape[1]
    target=np.stack([(inputs.ranks(t)-.5)*n/(n-1) for t in y])
    return Model(x,z,list(zip(u,v,strict=True)),target,INITIAL[keep],[GROUPS[i] for i in keep],
                 shared,personal)


def dense(fit,rho):
    """Literal covariance solve for small synthetic checks, never needed at scale."""
    n=fit.y.size
    variance=fit.initial*np.exp(rho)
    X=np.column_stack([np.vstack(fit.X),block_diag(*fit.Z)])
    w=variance[np.r_[fit.shared,np.tile(fit.personal,len(fit.y))]]
    covariance=np.eye(n)+(X*w)@X.T
    t=fit.y.ravel()
    alpha=np.linalg.solve(covariance,t)
    degrees=n-len(fit.y)+2
    loss=.5*(np.linalg.slogdet(covariance)[1]+degrees*np.log((.08+t@alpha)/degrees)
             +np.sum((rho/PRIOR_SD)**2))
    return loss,w*(X.T@alpha)


def solve(fit,rho):
    """Eliminate each personal covariance first, then solve the shared system."""
    x,z,y=fit.X,fit.Z,fit.y
    p=x.shape[2]
    var=fit.initial*np.exp(rho)
    a,b=var[fit.shared],var[fit.personal]
    # V is block diagonal, so neither the full covariance nor the large
    # zero-padded personal design is needed for fitting.
    wx,wy,wz=x,y,z
    determinant=0.
    if len(b):
        blocks=np.concatenate([x,y[:,:,None],z],axis=2)
        for j,g in enumerate(z):
            factor=cho_factor(np.eye(len(g))+(g*b)@g.T,lower=True)
            determinant+=2*np.log(factor[0].diagonal()).sum()
            blocks[j]=cho_solve(factor,blocks[j])
        wx,wy,wz=blocks[:,:,:p],blocks[:,:,p],blocks[:,:,p+1:]
    matrix=x.reshape(-1,p)
    precision=np.diag(1/a)+matrix.T@wx.reshape(-1,p)
    factor=cho_factor(precision,lower=True)
    determinant+=np.log(a).sum()+2*np.log(factor[0].diagonal()).sum()
    posterior=cho_solve(factor,np.eye(p))
    beta=posterior@(matrix.T@wy.ravel())
    alpha=wy-wx@beta
    gamma=np.einsum('ijk,ij->ik',z,alpha)*b
    degrees=y.size-len(y)+2
    noise=(.08+np.sum(y*alpha))/degrees
    loss=.5*(determinant+degrees*np.log(noise)+np.sum((rho/PRIOR_SD)**2))
    # Each trace is the effective degrees of freedom of a random component.
    shared=1-posterior.diagonal()/a-beta**2/(a*noise)
    gradient=np.bincount(fit.shared,shared,minlength=len(rho))
    if len(b):
        cross=z.transpose(0,2,1)@wx
        trace=np.einsum('ijk,ijk->k',z,wz)-np.einsum('ijk,ijk->j',cross,cross@posterior)
        personal=b*trace-np.sum(gamma**2,axis=0)/(b*noise)
        gradient+=np.bincount(fit.personal,personal,minlength=len(rho))
    return loss,.5*gradient+rho/PRIOR_SD**2,beta,gamma


def predict(fit,beta,gamma):
    return np.concatenate([project((u@beta+v@g)[:,None])[:,0]
                           for (u,v),g in zip(fit.queries,gamma,strict=True)])


def optimize(fit,mode):
    trace=[]
    def objective(rho):
        value,score=solve(fit,rho)[:2]
        trace.append(float(value))
        return value,score
    rho=np.zeros_like(fit.initial)
    if mode=='fixed':
        message='Fixed variances'
        iterations=0
        objective(rho)
    else:
        opt=minimize(objective,rho,method='L-BFGS-B',jac=True,bounds=[(-5.,5.)]*len(rho),
                     options=dict(maxiter=20,ftol=1.e-9))
        inputs.check(opt.success or opt.status==1,str(opt.message))
        message,iterations,rho=str(opt.message),int(opt.nit),opt.x
    value,gradient,beta,gamma=solve(fit,rho)
    inputs.check(np.isfinite(value) and value<=trace[0]+1.e-8 and np.isfinite(gradient).all(),
                 'Invalid restricted likelihood')
    info=dict(objective=float(value),initial=trace[0],conclusion=message,iterations=iterations,
              evaluations=len(trace),max_absolute_gradient=float(abs(gradient).max()),
              variance=dict(zip(fit.labels,(fit.initial*np.exp(rho)).tolist(),strict=True)))
    return rho,beta,gamma,info


def issue(pin):
    files={}
    params={}
    summary={}
    start=time.monotonic()
    listing=inputs.read(ROOT/'program.json',pin)
    for name,value in listing.items():
        inputs.checked(inputs.REPO/name,value)
        inputs.checked(ROOT/'source'/name,value)
    for site in inputs.SITES:
        a,y,q,ids,ends=read_site(site)
        maps=design(a,q)
        summary[site]=dict(people=len(q),queries=len(ids),methods={})
        columns=[]
        for mode in MODES:
            fit=prepare(maps,y,mode)
            rho,beta,gamma,info=optimize(fit,mode)
            columns.append(predict(fit,beta,gamma))
            path=ROOT/'params'/f'{site}_{mode}.npz'
            with path.open('xb') as f:
                np.savez(f,rho=rho,beta=beta,gamma=gamma)
            params[str(path.relative_to(ROOT))]=inputs.sha(path)
            summary[site]['methods'][mode]=info
            print(site,mode,info['iterations'],round(time.monotonic()-start,2),
                  inputs.guard(2_900_000_000),flush=True)
            del fit
        pred=np.column_stack(columns)
        inputs.check(pred.shape==(len(ids),len(NAMES)) and np.isfinite(pred).all(),'Incomplete bank')
        path=ROOT/(site+'.npz')
        with path.open('xb') as f:
            np.savez(f,pred=pred,ids=ids,ends=ends,names=NAMES)
        files[path.name]=inputs.sha(path)
        del maps
    inputs.check(sum(v['queries'] for v in summary.values())==107323 and
                 sum(v['people'] for v in summary.values())==140,'Historical cohort mismatch')
    for name,value in listing.items():
        inputs.checked(inputs.REPO/name,value)
    diagnostics=inputs.write(ROOT/'fits.json',summary)
    record=dict(study=908,lock=pin,names=NAMES,files=files,nominee=NAMES[-1],parameters=params,
                diagnostics=diagnostics,manifest=inputs.PIN,marker=inputs.INPUT,
                peak=inputs.guard(2_900_000_000),elapsed=time.monotonic()-start)
    return inputs.write(ROOT/'issued.json',record)


if __name__=='__main__':
    print('Issued',issue(sys.argv[1]),flush=True)

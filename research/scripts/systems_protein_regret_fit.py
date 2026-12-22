"""Study 855. Worst-site excess risk and marker-specific responses."""
import numpy as np
from scipy.optimize import brentq, minimize


PENALTY=np.r_[np.full(18,.00005),np.full(62,.0004)]
ALL=np.arange(80)
LINEAR=np.arange(18)
MARGINAL=np.delete(np.arange(68),np.arange(26,68,10))
# Mean, shared, linear, marginals only, global, local, rotated and nominated.
ACTIVE=(ALL,ALL,LINEAR,MARGINAL,ALL,ALL,ALL,ALL)


def oracle(grams):
    """Lowest held error for each marker, over 18 singles and 459 mixtures."""
    i,j=np.triu_indices(18,1)
    diagonal=grams.diagonal(axis1=1,axis2=2)
    costs=[diagonal]
    for w in (.25,.5,.75):
        costs.append(w*w*diagonal[:,i]+(1-w)**2*diagonal[:,j]+2*w*(1-w)*grams[:,i,j])
    return np.concatenate(costs,axis=1).min(1)


def solve(g,penalty,shared):
    """Solve the shared vector and the six deviations by block elimination."""
    h=g[:,:-1,:-1]
    y=g[:,:-1,-1]
    if shared:
        b=np.linalg.solve(h.mean(0)+np.diag(penalty),y.mean(0))
        return b,np.broadcast_to(b,y.shape)
    d=np.diag(16*penalty)
    # w_m = s_m + M_m b. The shared normal equation is 17 b = 16 mean(w_m).
    law=np.linalg.solve(h+d,np.concatenate([y[:,:,None],np.broadcast_to(d,h.shape)],axis=2))
    s,matrix=law[:,:,0],law[:,:,1:]
    b=np.linalg.solve(17*np.eye(len(penalty))-16*matrix.mean(0),16*s.mean(0))
    return b,s+matrix@b


def minimax(training,baselines,penalty,robust,shared):
    """The maximum site regret is a linear maximization over a four-site simplex."""
    k=len(training)
    def inner(weights):
        combined=np.einsum('s,smij->mij',.5*weights+.5/k,training)
        base,w=solve(combined,penalty,shared)
        error=np.c_[w,-np.ones(6)]
        risk=np.einsum('mi,smij,mj->s',error,training,error)/6-baselines
        ridge=penalty@(base**2+16*((w-base)**2).mean(0))
        obj=.5*(risk.mean()+weights@risk)+ridge
        return obj,risk,w,base,combined

    def dual(lam):
        objective,risk,*_=inner(lam)
        return -objective*1.e4,-risk*5.e3

    lam=np.ones(k)/k
    if robust:
        fit=minimize(dual,lam,jac=True,bounds=[(0.,1.)]*k,
                     constraints=[dict(type='eq',fun=lambda x:x.sum()-1.,jac=lambda x:np.ones_like(x))],
                     method='SLSQP',options={'ftol':1.e-13,'maxiter':100})
        lam=fit.x.clip(0.,1.)
        lam/=lam.sum()
        # If needed refine by moving mass between an active site and the worst one.
        for _ in range(256):
            risk=inner(lam)[1]
            if risk.max()-lam@risk<1.e-10:
                break
            i=int(risk.argmax())
            j=int(np.where(lam>0,risk,np.inf).argmin())
            direction=np.eye(k)[i]-np.eye(k)[j]
            def slope(t):
                return inner(lam+t*direction)[1]@direction
            step=lam[j] if slope(lam[j])>=0. else brentq(slope,0.,lam[j])
            lam+=step*direction
    objective,risk,w,base,g=inner(lam)
    gap=.5*(risk.max()-lam@risk) if robust else 0.
    gradient=np.einsum('mij,mj->mi',g[:,:-1,:-1],w)-g[:,:-1,-1]
    error=np.max(abs(gradient.mean(0)+penalty*base))
    if not shared:
        error=max(error,np.max(abs(gradient+16*penalty*(w-base))))
    if not (error<1.e-10 and -1.e-12<=gap<1.e-9 and lam.min()>=0 and abs(lam.sum()-1)<1.e-10):
        raise ArithmeticError('Unverified primary or dual equations')
    return w,dict(dual=lam.tolist(),regret=risk.tolist(),gap=gap,objective=objective,gradient=error)


def train(sites,pair):
    if len(sites)!=6 or len(set(pair))!=2 or not set(pair)<=set(sites):
        raise ValueError('Two distinct held cohorts required')
    labs=[s for s in sites if s not in pair]
    matrix=np.stack([sites[s][0] for s in labs])
    best=np.stack([oracle(sites[s][2]) for s in labs])
    w=np.zeros((8,6,80))
    checks=[]
    for j in (0,1,2,3,7):
        ids=ACTIVE[j]
        cols=np.r_[ids,80]
        fit,check=minimax(matrix[:,:,cols,:][:,:,:,cols],best.mean(1),PENALTY[ids],j!=0,j==1)
        w[j][:,ids]=fit
        checks.append(check)
    w[4]=w[6]=w[7]
    return w,dict(training=labs,oracle=best.tolist(),checks=checks)


def personalize(global_weights,site):
    """Use only the receiving cohort's cross-fitted reference residuals."""
    weights=global_weights.copy()
    for j,ids in enumerate(ACTIVE):
        if j==4:
            continue
        gram=site[1] if j==6 else site[0]
        if j==1:
            gram=gram.mean(0,keepdims=True)
        lhs=gram[:,ids,:][:,:,ids]
        d=20*PENALTY[ids]
        target=gram[:,ids,-1]+d*global_weights[j][:,ids]
        solution=np.linalg.solve(lhs+np.diag(d),target[...,None])[...,0]
        residual=np.einsum('mij,mj->mi',lhs+np.diag(d),solution)-target
        if not np.max(abs(residual))<1.e-10:
            raise ArithmeticError('Unverified local adjustment')
        weights[j][:,ids]=solution
    return weights

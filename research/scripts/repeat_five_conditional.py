"""Separate changes to the observed-data distribution from conditional marker prediction."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from scripts import repeat_five_joint as joint
from scripts.repeat_five_hybrid import solve
from scripts.repeat_percentile_projection import project

MODES = ('centers','updates','balanced')
CONTROLS = ('linear','global_only','shuffle','diagonal','no_y')
METHODS = (tuple('visible_'+k for k in MODES)+('conditional_raw',)+tuple('gate_'+k for k in CONTROLS)
           +('conditional_reference',)+tuple('conditional_'+k for k in MODES+CONTROLS)
           +('conditional_alone','conditional'))


def visible(x,person,y,v,mode,*,steps=32):
    """Use one sample for choosing centers and another for updating the density."""
    if mode not in MODES+('reference','both'):
        raise ValueError('Unknown density experiment')
    n = len(y)
    include_initial = mode in ('centers','both')
    initial = joint.initial(x if include_initial else x[:n],8)
    start = len(x) if mode=='both' else n
    params = joint.update(x[:start],person[:start],y,v,initial[:start])
    count = n if mode in ('centers','reference') else len(x)
    weights = np.ones(count)
    if mode=='balanced':
        refs = np.bincount(person[:n])
        queries = np.bincount(person[n:],minlength=len(refs))
        if (queries==0).any():
            raise ValueError('Each person requires query cells')
        weights[n:] = (refs/queries)[person[n:]]
    for _ in range(steps):
        p = joint.posterior(x[:count],person[:count],params,y,v)
        params = joint.update(x[:count],person[:count],y,v,p*weights[:,None])
    return params


def basis(x,person,people,*,linear=False,global_only=False):
    """Separate personal intercepts and linear and quadratic log-count terms."""
    intercept = np.ones((len(x),1)) if global_only else np.eye(people)[person]
    penalty = np.r_[np.full(intercept.shape[1],2.),np.full(5,4.)]
    if linear:
        return np.c_[intercept,x],penalty
    a,b = np.triu_indices(5,1)
    return np.c_[intercept,x,x*x,x[:,a]*x[:,b]],np.r_[penalty,np.full(15,12.)]


def objective(flat,z,penalty,assignments):
    coeff = flat.reshape(z.shape[1],-1)
    log_prob = log_softmax(z@coeff,axis=1)
    prior = penalty[:,None]*coeff
    loss = .5*(coeff*prior).sum()-(assignments*log_prob).sum()
    grad = z.T@(np.exp(log_prob)-assignments)+prior
    return loss,grad.ravel()


def fit_gate(z,penalty,assignments,previous):
    width = z.shape[1]
    initial = np.zeros(width*assignments.shape[1]) if previous is None else previous.ravel()
    fit = minimize(objective,initial,args=(z,penalty,assignments),jac=True,method='L-BFGS-B',
                   options=dict(maxiter=400,gtol=1.e-6,ftol=1.e-15,maxcor=14))
    coeff = fit.x.reshape(width,-1)
    # Subtracting a row mean preserves each probability and minimizes the ridge norm.
    coeff -= coeff.mean(1,keepdims=True)
    stationarity = float(np.abs(objective(coeff.ravel(),z,penalty,assignments)[1]).max())
    if not stationarity<.001:
        raise ArithmeticError(f'Unresolved conditional gradient {stationarity}')
    return coeff,stationarity


def conditional(x,person,y,v,*,steps=32,linear=False,global_only=False,diagonal=False,no_y=False):
    """Conditional EM using a multinomial ridge and the archived tie-aware regressions."""
    n = len(y)
    x,person = x[:n],person[:n]
    z,penalty = basis(x,person,person.max()+1,linear=linear,global_only=global_only)
    p = joint.initial(x,8)
    gate = None
    worst = 0.
    for step in range(steps+1):
        gate,grad = fit_gate(z,penalty,p,gate)
        worst = max(worst,grad)
        _,_,_,coef,cov = joint.update(x,person,y,v,p,diagonal)
        if step==steps:
            break
        logits = z@gate
        if not no_y:
            for j in range(8):
                residual = y-coef[j,0]-x@coef[j,1:]
                logits[:,j] += joint.log_density(residual,cov[j],v)
        p = softmax(logits,axis=1)
    return gate,coef,cov,worst


def direct(queries,maps,gate,coef,cov,*,linear=False,global_only=False):
    forecasts = []
    for i,x in enumerate(queries):
        z,_ = basis(x,np.full(len(x),i),len(queries),linear=linear,global_only=global_only)
        prob = softmax(z@gate,axis=1)
        means = np.einsum('np,kpd->nkd',np.c_[np.ones(len(x)),x],coef)
        rank = np.empty_like(means)
        for j,(cuts,mid) in enumerate(maps[i]):
            rank[:,:,j] = joint.mapped(means[:,:,j],cov[:,j,j],cuts,mid)
        pred = (rank*prob[:,:,None]).sum(1)
        forecasts.append(project(pred-pred.mean(0)+.5))
    return forecasts


def predict_direct(panels,measured,*,steps=32):
    if (measured.shape!=(len(panels),128,6) or any(t.shape[1]!=5 or len(t)<=128 for t in panels)
            or np.any(measured<0) or not np.isfinite(measured).all()):
        raise ValueError('Invalid reference data')
    logs = [np.log1p(np.asarray(t,dtype=float)) for t in panels]
    z = [(v-v.mean(0))/np.maximum(v.std(0),.15) for v in logs]
    queries = [v[128:] for v in z]
    x = np.vstack([v[:128] for v in z]+queries)
    ids = np.arange(len(z))
    person = np.r_[np.repeat(ids,128),np.repeat(ids,list(map(len,queries)))]
    y,v,maps = joint.transform(measured)
    forecasts = {}
    diagnostics = dict(stationarity=0.,centering=0.,min_eigenvalue=np.inf)
    for mode in MODES:
        params = visible(x,person,y,v,mode,steps=steps)
        forecasts['visible_'+mode] = joint.expectations(queries,maps,params,False)
    for name in ('raw',)+CONTROLS:
        shuffled = name=='shuffle'
        if shuffled:
            rng = np.random.default_rng(433)
            a,b,_ = joint.transform(np.stack([rng.permutation(t) for t in measured]))
        else:
            a,b = y,v
        design = dict(linear=name=='linear',global_only=name=='global_only')
        gate,coef,cov,grad = conditional(x,person,a,b,steps=steps,**design,
                                         diagonal=name=='diagonal',no_y=name=='no_y')
        diagnostics['stationarity'] = max(diagnostics['stationarity'],grad)
        diagnostics['centering'] = max(diagnostics['centering'],float(np.abs(gate.sum(1)).max()))
        diagnostics['min_eigenvalue'] = min(diagnostics['min_eigenvalue'],float(np.linalg.eigvalsh(cov).min()))
        key = 'conditional_raw' if name=='raw' else 'gate_'+name
        forecasts[key] = direct(queries,maps,gate,coef,cov,**design)
    return forecasts,diagnostics


def menus():
    fixed = np.delete(np.arange(100),93)
    extra = [[102],[103],[104],[105]]+[[102,i] for i in range(107,112)]+[[106],[102,106]]
    return {k:np.r_[fixed,js] for k,js in zip(METHODS[9:],extra,strict=True)}


def fits(grams,exclude=None):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown laboratory')
    g = np.stack([m for k,m in grams.items() if k!=exclude])
    if g.shape[1:]!=(113,113) or not np.isfinite(g).all():
        raise ValueError('Require 112 regressors and one target')
    penalty = np.full(112,.0001)
    penalty[np.r_[:54,68:81,91:112]] = .00001
    weights,checks = {},{}
    for name,indices in menus().items():
        h = g[:,indices,:][:,:,indices]+np.diag(penalty[indices])
        values,checks[name] = solve(h,g[:,indices,-1],.5)
        weights[name] = np.zeros(112)
        weights[name][indices] = values
    return weights,checks

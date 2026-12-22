"""Cross-laboratory ridge regression with a bound on worst-site excess loss."""
import numpy as np
from scipy.optimize import brentq, minimize

PUBLIC = tuple('cohort_'+key+suffix for key in ('tabicl','dpt')
               for suffix in ('','_centered','_adjusted','_tied')) + (
                   'cohort_extra_2','neighbor_tree_shuffled','neighbor_tree')
METHODS = ('hybrid_mean','hybrid_worst','hybrid_old','hybrid_trees','hybrid_engines',
           'hybrid_no_icl','hybrid_no_dpt','hybrid_untied','hybrid')


def historical_bank(names,forecasts,nominee):
    if (len(names)!=len(set(names)) or len(names)!=len(forecasts) or nominee not in names):
        raise ValueError('Require unique ordered forecasts including the nominee')
    bank = dict(zip(names,forecasts,strict=True))
    bank[nominee] = bank.pop(nominee)
    return bank


def extend(original,predictions):
    """Reuse only 423's actual nominee design, excluding control-only columns."""
    if (original.ndim!=3 or original.shape[1:]!=(6,101)
            or predictions.shape!=(11,len(original),6)):
        raise ValueError('Misaligned or incomplete prediction bank')
    extra = predictions[[3,7,8,9,10,2,6]].transpose(1,2,0)-.5
    x = np.concatenate((original[:,:,:95],extra),axis=2)
    if not np.isfinite(x).all():
        raise ValueError('Missing design column')
    return x


def menus():
    group = np.arange(100)
    specs = [(group,0.),(group,1.),(group[:95],.5),(np.r_[:95,97:100],.5),
             (group[:97],.5),(np.delete(group,95),.5),(np.delete(group,96),.5),
             (np.r_[:95,97:102],.5),(group,.5)]
    return dict(zip(METHODS,specs,strict=True))


def solve(h,b,strength):
    """Solve the dual with independent upper and lower bounds on the primal."""
    n = len(b)
    if (not n or not 0.<=strength<=1. or b.ndim!=2 or h.shape!=(n,b.shape[1],b.shape[1])
            or not np.isfinite(h).all() or not np.isfinite(b).all()
            or np.max(abs(h-h.transpose(0,2,1)))>1.e-12):
        raise ValueError('Require symmetric ridge moments and a valid risk fraction')
    np.linalg.cholesky(h)
    optimum = np.linalg.solve(h,b[:,:,None])[:,:,0]
    start = np.full(n,1./n)

    def evaluate(alpha):
        # Remove small numerical violations of the simplex before certifying.
        a = np.maximum(0.,alpha)
        a /= a.sum()
        weights = (1.-strength)*start+strength*a
        gram = np.tensordot(weights,h,axes=1)
        rhs = weights@b
        w = np.linalg.solve(gram,rhs)
        delta = w-optimum
        costs = np.einsum('li,lij,lj->l',delta,h,delta)
        lower = float(weights@costs)
        upper = float((1.-strength)*costs.mean()+strength*costs.max())
        return w,weights,costs,lower,upper

    initial = evaluate(start)
    scale = max(initial[-1],1.e-10)
    def dual(alpha):
        _,_,costs,lower,_ = evaluate(alpha)
        return -lower/scale,-strength*costs/scale

    if initial[-1]-initial[-2]>1.e-12:
        answer = minimize(dual,start,jac=True,method='SLSQP',bounds=[(0.,1.)]*n,
                          constraints=dict(type='eq',fun=lambda a:a.sum()-1.,jac=lambda a:np.ones(n)),
                          options=dict(maxiter=500,ftol=1.e-14))
        a = np.maximum(0.,answer.x)
        a /= a.sum()
        final = evaluate(a)
        # A tiny dual improvement can still leave the worst site above the
        # certificate tolerance. Transfer weight until two active risks agree.
        for _ in range(100):
            if final[-1]-final[-2]<=1.e-10:
                break
            costs = final[2]
            left = np.argmin(np.where(a>0.,costs,np.inf))
            right = np.argmax(costs)
            direction = np.eye(n)[right]-np.eye(n)[left]
            def slope(step):
                c = evaluate(a+step*direction)[2]
                return c[right]-c[left]
            step = a[left]
            if slope(step)<0.:
                step = brentq(slope,0.,step,xtol=1.e-15)
            a += step*direction
            final = evaluate(a)
    else:
        final = initial
    w,weights,costs,lower,upper = final
    gap = upper-lower
    if not -1.e-12<=gap<=1.e-9 or weights.min()<0. or abs(weights.sum()-1.)>1.e-12:
        raise ArithmeticError(f'Unresolved excess loss gap {gap}')
    return w,dict(upper=upper,lower=lower,gap=gap,weights=weights.tolist(),excess=costs.tolist())


def fits(grams,exclude=None):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown laboratory')
    g = np.stack([m for k,m in grams.items() if k!=exclude])
    if g.shape[1:]!=(103,103) or not np.isfinite(g).all():
        raise ValueError('Require 102 regressors and one target')
    penalty = np.full(102,.0001)
    penalty[np.r_[:54,68:81,91:102]] = .00001
    coefficients,receipts = {},{}
    for name,(indices,strength) in menus().items():
        h = g[:,indices,:][:,:,indices]+np.diag(penalty[indices])
        values,receipts[name] = solve(h,g[:,indices,-1],strength)
        coefficients[name] = np.zeros(102)
        coefficients[name][indices] = values
    return coefficients,receipts

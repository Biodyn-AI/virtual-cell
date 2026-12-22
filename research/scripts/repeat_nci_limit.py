"""Finite-panel limits on the growth error of nonnegative forecast averages."""
import numpy as np
from scipy.optimize import linprog


def validate(r,w):
    if (r.ndim!=2 or min(r.shape)<1 or not np.isfinite(r).all() or w.shape!=(len(r),)
            or not np.isfinite(w).all() or w.min()<=0.):
        raise ValueError('Require a complete residual matrix and strictly positive observation weights')


def envelope(r):
    """Distance from each answer to the interval spanned by the available predictions."""
    return np.maximum(0.,np.maximum(r.min(1),-r.max(1)))


def describe(r,w):
    validate(r,w)
    above,below = r.min(1)>0.,r.max(1)<0.
    distance = envelope(r)
    summary = {}
    for key,mask in [('above',above),('below',below),('within',~(above|below))]:
        summary[key+'_n'] = int(mask.sum())
        summary[key+'_weight'] = float(w[mask].sum())
        summary[key+'_loss'] = float(w[mask]@distance[mask])
    return summary


def certificate(r,w,mix,u):
    """The dual remains a valid lower bound even if optimization was incomplete."""
    validate(r,w)
    if (mix.shape!=(r.shape[1],) or not np.isfinite(mix).all() or mix.min()<0.
            or abs(mix.sum()-1.)>1.e-12 or u.shape!=w.shape or not np.isfinite(u).all()
            or np.any(np.abs(u)>w)):
        raise ValueError('Infeasible mixture or dual vector')
    lower = max(w@envelope(r),(u@r).min())
    upper = w@np.abs(r@mix)
    return float(lower),float(upper)


def optimize(r,w):
    """Maximize t subject to t <= u @ r[:,j] for every base estimate j."""
    validate(r,w)
    n,m = r.shape
    constraints = np.column_stack([-r.T,np.ones(m)])
    # Scaling the objective and bounds keeps the dual variables away from machine zero.
    factor = n/w.sum()
    fit = linprog(np.r_[np.zeros(n),-1.],A_ub=constraints,b_ub=np.zeros(m),
                  bounds=np.vstack([factor*np.c_[-w,w],[-np.inf,np.inf]]),method='highs-ds',
                  options={'dual_feasibility_tolerance':1.e-9,'primal_feasibility_tolerance':1.e-9})
    if not fit.success:
        raise ArithmeticError(fit.message)
    coefficients = np.maximum(0.,-fit.ineqlin.marginals)
    mix = coefficients/coefficients.sum()
    u = np.clip(fit.x[:-1]/factor,-w,w)
    lo,hi = certificate(r,w,mix,u)
    if not -1.e-9<=hi-lo<1.e-6:
        raise ArithmeticError(f'Unresolved certificate gap {hi-lo}')
    return mix,u


def bounds(r,w,mix,u,reference,weights):
    """Reweight the original dual and use the better feasible prediction in each draw."""
    certificate(r,w,mix,u)
    if (weights.ndim!=2 or weights.shape[1]!=len(r) or not np.isfinite(weights).all()
            or weights.min()<0. or reference.shape!=w.shape or not np.isfinite(reference).all()):
        raise ValueError('Invalid sensitivity inputs')
    witness = (u/w)[:,None]*r
    lo = np.maximum(weights@envelope(r),(weights@witness).min(1))
    hi = np.minimum(weights@np.abs(r@mix),weights@reference)
    if np.max(lo-hi)>1.e-9:
        raise ArithmeticError('Inconsistent reweighted certificates')
    return lo,hi


def restricted(r,w,initial=12):
    """Add violated dual inequalities and stop only with a full-panel certificate."""
    validate(r,w)
    if initial<1:
        raise ValueError('Require at least one initial predictor')
    m = r.shape[1]
    active = np.argsort(w@np.abs(r),kind='stable')[:initial]
    counts = []
    while True:
        counts.append(len(active))
        mix = np.zeros(m)
        mix[active],u = optimize(r[:,active],w)
        low,high = certificate(r,w,mix,u)
        if -1.e-9<=high-low<1.e-6:
            return mix,u,counts
        cut = u@r
        cut[active] = np.inf
        missing = np.flatnonzero(cut<high-1.e-7)
        if not len(missing):
            raise ArithmeticError('No violated inequality found for the unresolved gap')
        active = np.r_[active,missing[np.argsort(cut[missing],kind='stable')[:initial]]]

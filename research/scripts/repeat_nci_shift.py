"""Calibrate middle-dose growth as the distribution of single-dose effects shifts."""
import numpy as np
from scipy.optimize import minimize

ARMS = ('shift_reference','shift_unweighted','shift_reduced','shift_linear',
        'shift_scale','shift_neural','shift')


def design(mono, bank, mode='shift'):
    """Treat the more permissive drug symmetrically, averaging exact ties."""
    n = len(mono)
    keys = ('common_stack','neural_direct','neural_nci','mean_neural','mean_boosting','nci')
    if (mode not in ARMS or not n or mono.shape!=(n,2,3) or not np.isfinite(mono).all()
            or any(np.shape(bank[k])!=(n,) or not np.isfinite(bank[k]).all() for k in keys)):
        raise ValueError('Require complete single-agent and component forecasts')
    middle = mono[:,:,1]
    high = middle.max(1)
    role = (middle==high[:,None]).astype(float)
    role /= role.sum(1,keepdims=True)
    departure = high-((mono[:,:,0]+mono[:,:,2])*.5*role).sum(1)
    shared = (mono.min(2)-100.).clip(min=0.)
    band = 2*np.searchsorted([110.,130.],high,side='left')+(abs(departure)>10.)
    # An exact reading of 130 is assigned to the high stratum.
    band[high==130.] += 2
    gate = ((high-110.)/20.).clip(0.,1.)
    neural = (bank['neural_direct']+bank['neural_nci'])/2.
    starting = bank['mean_neural'] if mode=='shift_neural' else bank['common_stack']
    base = starting+gate*(neural-starting)
    common = [bank['mean_neural']-bank['mean_boosting'], base-bank['nci']]
    if mode!='shift_reduced':
        common += [(high-100.).clip(min=0.), (shared*role).sum(1),
                   (shared*(1.-role)).sum(1), departure]
    terms = np.column_stack([np.ones(n), (np.column_stack(common)/10.).clip(-5.,5.)])
    if mode!='shift_linear':
        partner = (middle.min(1)/100.).clip(0.,1.)
        terms = np.column_stack((terms, terms*gate[:,None], terms*partner[:,None]))
    return base, terms, band


def transport(source, pairs, query, query_pairs):
    """Match the six input strata without allowing poorly supported ratios to explode."""
    def distribution(group, labels):
        if (group.ndim!=1 or not len(group) or group.dtype.kind not in 'iu'
                or group.min()<0 or group.max()>=6 or labels.shape!=group.shape):
            raise ValueError('Require one stratum and pair label per grid')
        _, code, count = np.unique(labels,return_inverse=True,return_counts=True)
        weights = 1./(count[code]*len(count))
        return weights, np.bincount(group,weights=weights,minlength=6)

    w, prior = distribution(source,pairs)
    _, target = distribution(query,query_pairs)
    ratio = np.minimum(5.,(target+.01)/(prior+.01))
    adjusted = w*ratio[source]
    return adjusted/adjusted.sum(), ratio


def objective(coef, x, y, w, scale):
    """Smooth absolute error plus a unit squared penalty on the calibration."""
    residual = x@coef-y
    size = np.hypot(scale,residual)
    return w@(size-scale)+coef@coef, x.T@(w*residual/size)+2.*coef


def solve(x, y, w, scale):
    """Newton fit with a separate reweighted linear solution as a numerical check."""
    if (x.ndim!=2 or len(x)!=len(y) or y.shape!=w.shape or y.ndim!=1
            or not np.isclose(w.sum(),1.) or w.min()<0. or not (0.<scale<np.inf)
            or not all(np.isfinite(v).all() for v in (x,y,w))):
        raise ValueError('Require normalized weights and complete calibration inputs')
    def hessian(coef):
        weights = w*scale**2/np.hypot(scale,x@coef-y)**3
        return (x.T*weights)@x+2.*np.eye(x.shape[1])

    start = np.zeros(x.shape[1])
    fit = minimize(lambda v:objective(v,x,y,w,scale),start,jac=True,hess=hessian,
                   method='trust-exact',options={'gtol':1.e-10})
    if np.max(abs(fit.jac))>1.e-7:
        raise ArithmeticError('Calibration did not reach stationarity')
    v = start
    for _ in range(100):
        weighted = x.T*(w/np.hypot(scale,x@v-y))
        updated = np.linalg.solve(weighted@x+2.*np.eye(x.shape[1]), weighted@y)
        if np.max(abs(updated-v))<1.e-10:
            break
        v = updated
    gap = float(np.max(abs(updated-fit.x)))
    if gap>=1.e-6:
        raise ArithmeticError('Independent calibration disagreement')
    return fit.x,gap

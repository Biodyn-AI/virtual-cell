"""Average predictive distributions with separately calibrated weights at each measured quantile."""
import numpy as np
from scipy.optimize import minimize
from repeat_drug_quantile_pool import LEVELS, fit_pool


def apply_quantile_weights(experts, weights):
    """Return ordered weighted predictions and a flag for each row that required rearrangement."""
    values, weights = np.asarray(experts, float), np.asarray(weights, float)
    if (values.ndim != 3 or values.shape[2] != 5 or weights.shape != (5,values.shape[1])
            or not np.isfinite(values).all() or not np.isfinite(weights).all()
            or np.any(weights < -1e-8) or not np.allclose(weights.sum(1),1.,atol=1e-8,rtol=0.)):
        raise ValueError("Invalid five-quantile model forecasts or weights")
    combined = np.einsum("neq,qe->nq", values, weights)
    crossing = np.any(np.diff(combined, axis=1) < 0, axis=1)
    return np.sort(combined, axis=1), crossing


def fit_quantile_weights(experts, outcome, sample_weight, *, adjacent=.05, tied=False):
    """Fit five convex combinations, with a penalty for abrupt changes between adjacent quantiles."""
    x = np.asarray(experts, float)
    y, mass = np.asarray(outcome, float), np.asarray(sample_weight, float)
    if (x.ndim != 3 or x.shape[2] != 5 or not x.shape[1] or not len(x)
            or y.shape != (len(x),) or mass.shape != y.shape or np.any(mass <= 0)
            or not all(np.isfinite(v).all() for v in (x,y,mass)) or np.any(np.diff(x,axis=2)<0)
            or not np.isfinite(adjacent) or adjacent < 0):
        raise ValueError("Expected finite ordered calibration forecasts and positive weights")
    if tied:
        fitted = fit_pool(x,np.empty((len(x),0)),y,mass)
        return np.tile(fitted,(5,1))
    mass = mass/mass.sum()
    nmodels = x.shape[1]
    uniform = np.full((5,nmodels),1/nmodels)
    diff = y[:,None] - x.mean(1)
    scale = max(float(mass @ (2*np.maximum(LEVELS*diff,(LEVELS-1)*diff)).mean(1)),1e-12)
    # A common offset has no effect on a simplex combination. Removing it improves conditioning.
    offsets = x[:,:1,:]
    increments = x-offsets
    def objective(flat):
        coeff = flat.reshape(5,nmodels)
        residual = y[:,None]-offsets[:,0,:]-np.einsum("neq,qe->nq",increments,coeff)
        magnitude = np.hypot(residual,.0001)
        loss = mass @ (magnitude+(2*LEVELS-1)*residual).mean(1) / scale
        partial = -mass[:,None]*(residual/magnitude+2*LEVELS-1)/(5*scale)
        gradient = np.einsum("nq,neq->qe",partial,increments)
        shift = coeff-uniform
        jumps = np.diff(coeff,axis=0)
        loss += .02*np.square(shift).sum()/5 + adjacent*np.square(jumps).sum()/4
        gradient += .04*shift/5
        gradient[:-1] -= .5*adjacent*jumps
        gradient[1:] += .5*adjacent*jumps
        return float(loss), gradient.ravel()
    constraints = np.kron(np.eye(5),np.ones((1,nmodels)))
    solution = minimize(objective,uniform.ravel(),jac=True,method="SLSQP",
        bounds=[(0.,1.)]*uniform.size,constraints=[dict(type="eq",fun=lambda w:constraints@w-1.,jac=lambda w:constraints)],
        options={"ftol":1e-12,"maxiter":500})
    fitted = solution.x.reshape(5,nmodels)
    gradient = objective(solution.x)[1].reshape(5,nmodels)
    # The tangent plane's minimum is attained at the smallest derivative on each simplex.
    gap = (gradient*fitted).sum()-gradient.min(1).sum()
    if not solution.success or gap > 1e-5 or not np.allclose(fitted.sum(1),1.,rtol=0,atol=1e-8):
        raise RuntimeError(f"Unverified quantile-weight fit ({solution.message}, optimality gap {gap})")
    return fitted

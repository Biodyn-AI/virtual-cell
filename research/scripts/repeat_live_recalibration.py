"""Learn nondecreasing corrections for division risks from prior forecast blocks."""
import numpy as np
from scipy.optimize import lsq_linear

ARMS = ('linear', 'uniform', 'historical', 'motion', 'origin', 'weak', 'strong', 'recalibrated')


def mass(field, hour, *, uniform=False):
    """Normalize time decay separately in each recording."""
    if field.ndim != 1 or hour.shape != field.shape or not len(hour):
        raise ValueError('Need aligned, nonempty recording and clock vectors')
    units, group = np.unique(field, return_inverse=True)
    raw = np.ones(len(hour)) if uniform else np.exp2((hour-hour.max())/24.)
    return (len(field)/len(units))*raw/np.bincount(group, weights=raw)[group]


def design(prob, arm):
    """Use cumulative interval lengths so each slope can be constrained directly."""
    if (arm not in ARMS or prob.ndim != 2 or prob.shape[1] != 10 or not len(prob)
            or not np.all((prob >= 0) & (prob <= 1))):
        raise ValueError('Require a known arm and ten aligned probabilities')
    prior = np.r_[np.zeros(7), .25, .25, .5]
    if arm == 'motion':
        prob, prior = prob[:, 7:], prior[7:]
    elif arm == 'historical':
        prob, prior = prob[:, :7], np.r_[0., 0., np.full(5, .2)]
    knots = np.array([0., 1.] if arm == 'linear' else [0., .02, .10, .40, 1.])
    slopes = np.repeat(prior, len(knots)-1)
    shift = int(arm != 'origin')
    z = np.empty((len(prob), shift+len(slopes)))
    for j, width in enumerate(np.diff(knots)):
        z[:, shift+j::len(knots)-1] = (prob-knots[j]).clip(0., width)
    lower = np.zeros(z.shape[1])
    if shift:
        z[:, 0] = .02
        slopes = np.r_[0., slopes]
        lower[0] = -np.inf
    return z, slopes, lower


def fit(prob, event, field, hour, arm):
    """Solve the small positive-definite system with the original slope bounds."""
    z, prior, lower = design(prob, arm)
    if event.shape != (len(z),) or field.shape != event.shape or not np.isin(event, [0, 1]).all():
        raise ValueError('Need one observed outcome and recording per earlier prediction')
    w = mass(field, hour, uniform=arm == 'uniform')
    penalty = {'weak': .01, 'strong': 1.}.get(arm, .1)
    gram = z.T @ (w[:, None]*z) + penalty*np.eye(len(prior))
    rhs = z.T @ (w*event) + penalty*prior
    # Factoring the penalized normal matrix avoids repeated fits on millions of rows.
    factor = np.linalg.cholesky(gram)
    solution = lsq_linear(factor.T, np.linalg.solve(factor, rhs), bounds=(lower, np.inf),
                          method='bvls', tol=1.e-13)
    coef = solution.x
    gradient = z.T @ (w*(z@coef-event)) + penalty*(coef-prior)
    residual = np.where(coef > lower+1.e-10, gradient, np.minimum(gradient, 0.))
    if (not solution.success or (coef < lower-1.e-12).any()
            or not np.max(np.abs(residual)) < 1.e-7):
        raise ArithmeticError('Calibration did not satisfy constrained optimality')
    return coef

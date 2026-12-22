"""Calibrate marginal probabilities and joint odds on separate source cohorts."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from scripts.repeat_percentile_state import correct


def weights(sizes, receiving):
    """The receiving cohort does not contribute labels or enter the normalization."""
    if receiving not in sizes or len(sizes) < 2:
        raise ValueError('Specify a receiving and a source cohort')
    out = {}
    for site, people in sizes.items():
        if site == receiving:
            continue
        if not len(people) or min(people) <= 0:
            raise ValueError('Require at least one query per source participant')
        mass = 1./((len(sizes)-1)*len(people))
        out[site] = np.concatenate([np.full(n, mass/n) for n in people])
    return out


def objective(flat, x, offset, target, weight):
    """Return weighted negative log likelihood with a quadratic penalty and gradient."""
    scores = x @ flat.reshape(x.shape[1], -1)+offset
    if scores.shape[1] == 1:
        logit = scores[:, 0]
        losses = np.logaddexp(0., logit)-logit*target
        residual = (expit(logit)-target)[:, None]
    else:
        normalizer = logsumexp(scores, axis=1)
        rows = np.arange(len(scores))
        losses = normalizer-scores[rows, target]
        residual = np.exp(scores-normalizer[:, None])
        residual[rows, target] -= 1.
    gradient = x.T @ (residual*weight[:, None])
    return weight @ losses+.0015*(flat @ flat), gradient.ravel()+.003*flat


def coefficients(x, offset, target, weight):
    """Correct fixed logits. The first-order check applies to each coefficient."""
    shape = (x.shape[1], offset.shape[1])
    solution = minimize(objective, np.zeros(np.prod(shape)), args=(x, offset, target, weight),
                        jac=True, method='L-BFGS-B',
                        options=dict(ftol=1.e-13, gtol=1.e-8, maxiter=1000, maxcor=25))
    if not np.max(abs(solution.jac)) < 2.e-6:
        raise ArithmeticError('Calibration did not converge')
    return solution.x.reshape(shape)


def mixture(assigned, weight):
    """Convex log-loss fit using the probability each model assigned to the true class."""
    if (assigned.ndim != 2 or not assigned.size or weight.shape != (len(assigned),)
            or not (assigned.min() > 0 and assigned.max() <= 1)
            or not weight.min() > 0 or not np.isclose(weight.sum(), 1., atol=1e-12, rtol=0.)):
        raise ValueError('Require positive matched probabilities and normalized source weights')

    def loss(a):
        assigned_mix = assigned @ a
        return (-weight @ np.log(assigned_mix)+.00005*(a @ a),
                -assigned.T @ (weight/assigned_mix)+.0001*a)

    k = assigned.shape[1]
    answer = minimize(loss, np.full(k, 1./k), method='SLSQP', jac=True, bounds=[(0., 1.)]*k,
                      constraints={'type': 'eq', 'fun': lambda a: a.sum()-1.,
                                   'jac': lambda a: np.ones_like(a)},
                      options=dict(ftol=1.e-13, maxiter=500))
    a = answer.x.clip(0., 1.)
    a /= a.sum()
    gradient = loss(a)[1]
    if not gradient @ a-gradient.min() < 2.e-6:
        raise ArithmeticError('The simplex gap is too large')
    return a


def association(prob):
    """Log odds ratio for states neither, first high, second high, both high."""
    return np.log(prob) @ np.array([1., -1., -1., 1.])


def reconcile(marginal, log_odds):
    """Put the specified association into an otherwise independent table."""
    if (marginal.shape != (len(marginal), 2) or log_odds.shape != (len(marginal),)
            or not (marginal.min() > 0 and marginal.max() < 1)):
        raise ValueError('Require two interior probabilities and one log odds ratio per cell')
    a, b = marginal.T
    product = np.column_stack(((1.-a)*(1.-b), a*(1.-b), (1.-a)*b, a*b))
    return correct(product, np.exp(np.clip(log_odds, -8., 8.)))

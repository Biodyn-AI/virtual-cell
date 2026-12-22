"""Learn the weight of the visible kernel from cross-fitted reference errors."""
import numpy as np
from scipy.linalg import helmert, solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import softmax
from scipy.stats import rankdata

from scripts.repeat_percentile_residual import _solve


FACTORS = (0, 1, 4, 16, 64, 256)


def score(residual, covariance):
    """Gaussian fit criterion on contrasts that eliminate a free intercept."""
    transform = helmert(len(residual))
    chol = np.linalg.cholesky(transform @ covariance @ transform.T)
    whitened = solve_triangular(chol, transform @ residual, lower=True)
    return -np.log(chol.diagonal()).sum() - .5*len(whitened)*np.log(max(
        1.e-12, whitened @ whitened/len(whitened)))


def predict(x, y, query, direct, count):
    """Adapt each marker using the same subject's other marker scores."""
    if (x.shape != (128, 6) or y.shape != x.shape or query.ndim != 2 or query.shape[1] != 6
            or len(query) < 2 or any(t.dtype.kind not in 'ui' or t.min() < 0 for t in (x, y, query))
            or any(t.shape != (128+len(query), 6) or not (t.min() >= 0 and t.max() <= 1)
                   for t in (direct, count))):
        raise ValueError('Require 128 pairs and aligned rank predictions')
    start = .75*count + .25*direct
    residual = (rankdata(y, axis=0)-.5)/128 - start[:128]
    log = np.log1p(np.vstack((x, query)).astype(float))
    z = (log-log[:128].mean(0))/log[:128].std(0).clip(.15)
    visible = np.exp(-cdist(z, z[:128], 'sqeuclidean')/12)
    similar = np.exp(-cdist(count, count[:128], 'sqeuclidean')/.24)
    scores = np.empty((6, len(FACTORS)))
    predictions = np.empty((len(query), 6, len(FACTORS)))
    for j in range(6):
        traits = np.column_stack([count[:, j]-.5, direct[:, j]-count[:, j]])
        linear = .04*traits @ traits[:128].T
        for i,k in enumerate(FACTORS):
            kernel = linear + .0004*(k*visible+similar)
            covariance = kernel[:128]+.06*np.eye(128)
            scores[j, i] = score(residual[:, j], covariance)
            correction = _solve(kernel, residual[:, j], .06)
            pred = start[128:, j] + correction
            predictions[:, j, i] = (pred-pred.mean()+.5).clip(0, 1)

    output = {'factor_'+str(k):predictions[:, :, i] for i,k in enumerate(FACTORS)}
    shared = scores.mean(0)
    for name,value in [('shared_strength', shared), ('separate_strength', scores),
                       ('strength', .5*(scores+shared))]:
        weights = softmax(value, axis=-1)
        output[name] = (predictions*weights).sum(-1).clip(0, 1)
    return output, scores, weights

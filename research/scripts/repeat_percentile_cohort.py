"""Calibrate within-person ranks using paired cells shared across one laboratory."""
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from scipy.special import softmax

from scripts.repeat_percentile_score import percentile


SCALES = (0., .001, .004, .016, .064, .256, 1., 4.)


def _center(rows, size):
    groups = rows.reshape(-1, size, rows.shape[1])
    return (groups-groups.mean(1, keepdims=True)).reshape(rows.shape)


def fit(gram, response, size=128):
    """Fit independent amplitudes for each marker after removing each person's mean."""
    n = len(gram)
    if (size < 2 or not n or n % size or gram.shape != (n, n)
            or response.ndim != 2 or len(response) != n):
        raise ValueError('Require equal blocks of reference cells and corresponding outcomes')
    # Centering the Gram on both sides leaves one null direction per person.
    # These directions contribute zero log determinant and no target energy.
    centered = _center(_center(gram, size).T, size)
    eigen, basis = eigh(centered, overwrite_a=True, driver='evd')
    projection = basis.T @ _center(response, size)
    eigen = np.maximum(eigen, 0.)
    scales = np.array(SCALES)[:, None]
    variance = 1. + scales*eigen
    df = n - n//size
    energy = (1./variance) @ np.square(projection)
    score = -.5*(np.log(variance).sum(1, keepdims=True) + df*np.log((energy/df).clip(1.e-15)))
    # Average the fits under a uniform prior over the predefined amplitudes.
    shrink = (scales/variance).T @ softmax(score, axis=0)
    return _center(basis @ (shrink*projection), size), score


def _kernel(visible, count, ref, profile):
    return .5*np.exp(-cdist(visible, ref, 'sqeuclidean')/24) + .5*np.exp(
        -cdist(count, profile, 'sqeuclidean')/.24)


def correct(features, counts, start, labels):
    """Require cross-fitted reference estimates followed by blind query estimates."""
    if len(features) < 2:
        raise ValueError('Pooling requires multiple participants')
    for x, p, initial, y in zip(features, counts, start, labels, strict=True):
        if (x.ndim != 2 or x.shape[1] != 18 or len(x) < 130 or y.shape != (128, 6)
                or p.shape != (len(x), 6) or initial.shape != p.shape
                or not np.isfinite(x).all()
                or any(not (a.min() >= 0 and a.max() <= 1) for a in (p, initial))):
            raise ValueError('Expected 128 paired cells followed by at least two queries')
    ref, profile, prior = [np.vstack([v[:128] for v in group])
                           for group in (features, counts, start)]
    target = np.vstack([percentile(y) for y in labels])
    residual = target-prior
    gram = _kernel(ref, profile, ref, profile)
    shared, shared_score = fit(gram, residual)
    local, local_score = [], []
    for i in range(len(features)):
        block = slice(i*128, (i+1)*128)
        coef, score = fit(gram[block, block], residual[block])
        local.append(coef)
        local_score.append(score)
        gram[block, block] *= 1.25
    # Fit the null-prior and fixed-amplitude controls on the identical Gram.
    joint, score = fit(gram, np.column_stack((residual, target)))
    fixed = _center(_center(gram, 128).T, 128)
    fixed.flat[::len(fixed)+1] += 1./.064
    fixed_coef = np.linalg.solve(fixed, _center(residual, 128))
    predictions = {k: [] for k in ('cohort_local', 'cohort_shared', 'cohort_no_prior',
                                    'cohort_fixed', 'cohort_joint')}
    for i, (x, p, base) in enumerate(zip(features, counts, start, strict=True)):
        block = slice(i*128, (i+1)*128)
        cross = _kernel(x[128:], p[128:], ref, profile)
        baseline = base[128:]
        values = {'cohort_local': baseline + cross[:, block] @ local[i],
                  'cohort_shared': baseline + cross @ shared}
        cross[:, block] *= 1.25
        values['cohort_no_prior'] = cross @ joint[:, 6:]
        values['cohort_fixed'] = baseline + cross @ fixed_coef
        values['cohort_joint'] = baseline + cross @ joint[:, :6]
        for k, estimate in values.items():
            predictions[k].append((estimate-estimate.mean(0)+.5).clip(0, 1))
    return predictions, dict(local=np.stack(local_score), shared=shared_score, joint=score)

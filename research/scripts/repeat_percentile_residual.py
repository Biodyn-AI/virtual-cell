"""Within-person rank correction from 128 cross-fitted reference forecasts."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata


def folds():
    indices = np.arange(128)
    for k in range(8):
        test = indices//16 == k
        yield indices[~test], indices[test]


def _solve(kernel, response, penalty):
    # Subtract the reference feature centroid on both axes to fit a free intercept.
    centered = kernel-kernel[:128].mean(0)
    centered -= centered.mean(1, keepdims=True)
    coef = np.linalg.solve(centered[:128] + penalty*np.eye(128), response-response.mean(0))
    return centered[128:] @ coef + response.mean(0)


def update(x, y, query, direct, count):
    """Both forecasts concatenate out-of-fold references and held queries in order."""
    if (x.shape != (128, 6) or y.shape != x.shape or query.ndim != 2 or query.shape[1] != 6
            or len(query) < 2 or any(t.dtype.kind not in 'ui' or t.min() < 0 for t in (x, y, query))
            or any(t.shape != (128+len(query), 6) or not (t.min() >= 0 and t.max() <= 1)
                   for t in (direct, count))):
        raise ValueError('Require 128 pairs and aligned forecasts for references and queries')
    target = (rankdata(y, axis=0)-.5)/128
    start = .75*count + .25*direct
    residual = target-start[:128]
    log = np.log1p(np.vstack((x, query)).astype(float))
    z = (log-log[:128].mean(0))/log[:128].std(0).clip(.15)
    visible = np.exp(-cdist(z, z[:128], 'sqeuclidean')/12)
    similar = np.exp(-cdist(count, count[:128], 'sqeuclidean')/.24)
    smooth = .0004*(visible+similar)
    output = dict(initial=start[128:], kernel_rank=_solve(visible, target, 1.),
                  linear_rank=_solve(z @ z[:128].T, target, 16.),
                  smooth=start[128:]+_solve(smooth, residual, .06))
    linear_only = np.empty_like(start[128:])
    corrected = np.empty_like(linear_only)
    misaligned = np.empty_like(linear_only)
    for j in range(6):
        traits = np.column_stack([count[:, j]-.5, direct[:, j]-count[:, j]])
        linear = .04*traits @ traits[:128].T
        labels = residual[:, j]
        linear_only[:, j] = _solve(linear, labels, .06)
        updates = _solve(linear+smooth, np.column_stack([labels, np.roll(labels, 1)]), .06)
        corrected[:, j], misaligned[:, j] = updates.T
    output.update(linear=start[128:]+linear_only, misaligned=start[128:]+misaligned,
                  residual=start[128:]+corrected)
    return {name:(p-p.mean(0)+.5).clip(0, 1) for name,p in output.items()}

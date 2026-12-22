"""Transfer held-reference errors between cells with similar visible or predicted profiles."""
import numpy as np
from scipy.spatial.distance import cdist


def smooth(query, reference, errors):
    """Six Gaussian smoothers sharing two distance matrices and a zero-error prior."""
    visible = cdist(query[:, :6], reference[:, :6], 'sqeuclidean') / 6
    level = cdist(query[:, 6:], reference[:, 6:], 'sqeuclidean') / 6
    corrections = []
    for distance in (visible, level, .5*(visible+level)):
        for bandwidth in (.5, 2.):
            weight = np.exp(-distance / bandwidth)
            corrections.append((weight @ errors) / (16 + weight.sum(1, keepdims=True)))
    return np.stack(corrections, axis=2)


def _features(counts, control, matched):
    n = len(counts)
    if (n < 2 or counts.shape != (n, 6) or counts.dtype.kind not in 'ui' or counts.min() < 0
            or any(t.shape != counts.shape or not (t.min() >= 0 and t.max() <= 1)
                   for t in (control, matched))):
        raise ValueError('Require counts and aligned rank predictions for six markers')
    logged = np.log1p(counts.astype(float))
    z = (logged-logged.mean(0)) / logged.std(0).clip(.25)
    level = 4*(.5*(control+matched)-.5) * (n/(n-1))
    return np.column_stack((z, level))


def locality(counts, held, queries):
    """Construct own and peer directions alongside an exchangeable within-block control."""
    n = len(counts)
    if (n < 2 or counts.shape != (n, 128, 6) or held.shape != (n, 4, 128, 6)
            or len(queries) != n or not (held.min() >= 0 and held.max() <= 1)):
        raise ValueError('Require 128 aligned held references per participant')
    rng = np.random.default_rng(33201)
    references, errors = [], []
    for x, (control, _, matched, truth) in zip(counts, held, strict=True):
        for start in range(0, 128, 32):
            rows = slice(start, start+32)
            references.append(_features(x[rows], control[rows], matched[rows]))
            residual = (truth[rows]-.5*(control[rows]+matched[rows]))*(32/31)
            errors.append(np.column_stack((residual, rng.permutation(residual))))
    reference, residual = np.vstack(references), np.vstack(errors)
    owner = np.repeat(np.arange(n), 128)
    actual, shuffled = [], []
    for i, args in enumerate(queries):
        q = _features(*args)
        # Keep the original grouping for both controls. Stack the two target
        # matrices to share the kernel calculations without mixing their errors.
        correction = np.concatenate([smooth(q, reference[use], residual[use])
                                     for use in (owner == i, owner != i)], axis=2)
        correction *= (len(q)-1)/len(q)
        correction -= correction.mean(0)
        actual.append(correction[:, :6])
        shuffled.append(correction[:, 6:])
    return actual, shuffled

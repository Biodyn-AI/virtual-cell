"""Participant-level integrated count errors and fixed probability mixtures."""
from itertools import combinations
import numpy as np
from scripts.repeat_surface_score import GRID, WIDTHS

PERCENT = (25, 50, 75)


def reference(cdf, y):
    """Literal product of errors for each pair of predictors on a single marker."""
    error = cdf - (y[:, None] <= GRID[:-1])
    return np.array([[np.mean((a*b) @ WIDTHS) for b in error] for a in error])


def product(cdf, y):
    if (cdf.ndim != 3 or cdf.shape[1:] != (len(y), len(WIDTHS)) or not cdf.size
            or y.ndim != 1 or y.dtype.kind not in 'ui' or y.min() < 0
            or not (-1e-12 <= cdf.min() <= cdf.max() <= 1 + 1e-12)
            or np.min(np.diff(cdf, axis=2)) < -1e-12):
        raise ValueError('invalid forecasts or counts')
    error = np.subtract(cdf, y[:, None] <= GRID[:-1], dtype=float)
    error *= np.sqrt(WIDTHS)
    matrix = error.reshape(len(cdf), -1)
    gram = (matrix @ matrix.T) / len(y)
    # Check every diagonal independently, before the packed representation is used.
    direct = np.empty(len(cdf))
    target = y[:, None] <= GRID[:-1]
    for start in range(0, len(cdf), 32):
        rows = slice(start, start + 32)
        direct[rows] = (((cdf[rows] - target)**2) @ WIDTHS).mean(1)
    np.testing.assert_allclose(gram.diagonal(), direct, atol=1e-11, rtol=0.)
    np.testing.assert_allclose(gram, gram.T, atol=1e-11, rtol=0.)
    return (gram + gram.T) * .5


def packed(gram):
    """Use one triangle of each symmetric matrix for lossless storage."""
    n = gram.shape[-1]
    if gram.shape[-2] != n or not np.array_equal(gram, gram.swapaxes(-1, -2)):
        raise ValueError('expected symmetric matrix')
    i, j = np.triu_indices(n)
    return gram[..., i, j]


def unpack(rows, n):
    if rows.shape[-1] != n*(n+1)//2:
        raise ValueError('triangle width mismatch')
    gram = np.empty((*rows.shape[:-1], n, n), dtype=rows.dtype)
    i, j = np.triu_indices(n)
    gram[..., i, j] = gram[..., j, i] = rows
    return gram


def _indices(size, indices):
    cols = np.asarray(indices)
    if (cols.ndim != 1 or not len(cols) or cols.dtype.kind not in 'iu'
            or cols.min() < 0 or cols.max() >= size or len(np.unique(cols)) != len(cols)):
        raise ValueError('invalid roster indices')
    return cols


def alternatives(names, indices):
    cols = _indices(len(names), indices)
    if (len(names) != len(set(names)) or any(not k or '+' in k or ':' in k for k in names)):
        raise ValueError('ambiguous forecast labels')
    singles = [names[i] for i in cols]
    return singles + [f'{t}%:{a}+{b}' for t in PERCENT for a, b in combinations(singles, 2)]


def mixtures(gram, indices):
    """All individual risks followed by three blocks of two-method risks."""
    cols = _indices(gram.shape[-1], indices)
    i, j = np.triu_indices(len(cols), 1)
    singles = gram[..., cols, cols]
    left, right, cross = singles[..., i], singles[..., j], gram[..., cols[i], cols[j]]
    blocks = [singles]
    for t in PERCENT:
        w = t / 100
        blocks.append(w*w*left + (1-w)**2*right + 2*w*(1-w)*cross)
    return np.concatenate(blocks, axis=-1)


def assignment(cdf, y, rng, draws=1000):
    """Shuffle whole cells within the person, keeping the six markers together."""
    if cdf.shape != (len(y), 6, len(WIDTHS)) or y.shape != (len(y), 6):
        raise ValueError('expected one complete six-marker forecast')
    n = len(y)
    truth = (y[:, :, None] <= GRID[:-1]).astype(float)
    expected = ((cdf**2 - 2*cdf*truth.mean(0) + truth) @ WIDTHS).mean()
    orders = rng.permuted(np.broadcast_to(np.arange(n), (draws, n)), axis=1)
    weighted = (cdf * WIDTHS).reshape(n, -1)
    cross = weighted @ truth.reshape(n, -1).T
    predicted = ((cdf**2) @ WIDTHS).sum(1)
    measured = (truth @ WIDTHS).sum(1)
    pair_loss = (predicted[:, None] + measured - 2*cross) / 6
    np.testing.assert_allclose(pair_loss.mean(), expected, rtol=0, atol=1e-10)
    return expected, pair_loss[np.arange(n), orders].mean(1)

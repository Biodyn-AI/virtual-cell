"""Tell apart cells whose visible counts differ in conditional frequency."""
import numpy as np
from scipy.stats import rankdata

from scripts import repeat_five_transfer_gate as gate
from scripts.repeat_five_component import project
from scripts.repeat_five_tangent import coordinates, kernel, solve
from scripts.repeat_surface_score import GRID


MODES = ('parent', 'joint', 'marginal', 'rotated', 'only', 'linear')
METHODS = ('surprise_source', 'surprise_shared', 'surprise_marker', 'surprise_marginal',
           'surprise_rotated', 'surprise_only', 'surprise_linear', 'surprise_joint')


def predict(x, encoded, y, conditional, marginal):
    """Estimate only query-to-support and support-to-support similarities."""
    people, count, _ = y.shape
    if (not people or not count or y.shape[2] != 6 or x.shape != (people, x.shape[1], 5)
            or x.shape[1] <= count or encoded.shape != (*x.shape[:2], 64)
            or conditional.shape != (*x.shape[:2], 10) or marginal.shape != conditional.shape
            or not all(np.isfinite(a).all() for a in (x, encoded, y, conditional, marginal))
            or x.min() < 0 or y.min() < 0):
        raise ValueError('Require aligned counts and complete cell features')
    log = np.log1p(x.astype(float))
    z = (log-log.mean(1, keepdims=True))/log.std(1, keepdims=True, ddof=1).clip(.15)
    low = rankdata(x, axis=1, method='min')-1.
    high = rankdata(x, axis=1, method='max')
    raw = np.concatenate((z, (low+high)/x.shape[1]-1., (high-low)/x.shape[1]), axis=2)
    raw = coordinates(raw, count)
    learned = coordinates(encoded, count)
    # No held profile may be rotated into a measured row.
    rotated = np.concatenate([np.roll(a, 1, axis=1) for a in
                              (conditional[:, :count], conditional[:, count:])], axis=1)
    extra = {key: coordinates(values, count) for key, values in
             [('joint', conditional), ('rotated', rotated), ('marginal', marginal)]}
    size = people*count
    held = x.shape[1]-count
    ids = np.r_[np.repeat(np.arange(people), count), np.repeat(np.arange(people), held)]
    target = (y[..., None] <= GRID[:-1]).reshape(size, -1).astype(float)
    estimates = []
    error = 0.
    base = np.empty((len(ids), size))
    mixed = np.empty_like(base)
    for mode in MODES:
        transfer = extra.get(mode, extra['joint'])
        linear = mode == 'linear'
        weight = {'parent': 0., 'only': 1.}.get(mode, .25)
        for start in range(0, len(ids), 256):
            block = slice(start, start+256)
            # All nonlinear controls reuse exactly the parent similarity.
            if mode in ('parent', 'linear'):
                base[block] = .5*(kernel(raw[block], raw[:size], linear) +
                                  kernel(learned[block], learned[:size], linear))
            mixed[block] = (1.-weight)*base[block]
            if weight:
                mixed[block] += weight*kernel(transfer[block], transfer[:size], linear)
            mixed[block] += .05*(ids[block, None] == ids[:size])*(1.+mixed[block])
        values, check = solve(mixed, target)
        projected, residual = project(values.reshape(-1, 64))
        estimates.append(projected.reshape(people, held, 6, 64))
        error = max(error, check, residual)
    return np.stack(estimates, axis=1), error


def refit(training, query, labels, inner, outer, expected):
    """Reuse the original fitting procedure and verify the unchanged joint forecast."""
    p, q = training.copy(), query.copy()
    weights, predictions = {}, {}
    gap = 0.
    for i, mode in enumerate(MODES):
        p[:, 1], q[:, 1] = inner[:, i], outer[:, i]
        weights[mode], error = gate.fit(p, labels)
        gap = max(gap, error)
        estimates = gate.predict(q, weights[mode])
        predictions[mode] = estimates[:, -1]
        if mode == 'parent':
            np.testing.assert_array_equal(predictions[mode], expected)
        if mode == 'joint':
            for stage in ('shared', 'marker'):
                predictions[stage] = estimates[:, gate.METHODS.index('gating_'+stage)]
    predictions['source'] = outer[:, MODES.index('joint')]
    curves = np.stack([predictions[name.removeprefix('surprise_')] for name in METHODS], 1)
    return curves, weights, gap

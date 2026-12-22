"""Apply study 574 to unequal query sizes, retaining the 563 calibration protocol."""
import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import rankdata

from scripts import repeat_five_gating as gate
from scripts.repeat_five_component import project
from scripts.repeat_five_tangent import MODES, kernel
from scripts.repeat_five_transfer_gate import _source
from scripts.repeat_surface_score import GRID

METHODS = tuple('kernel_transfer_'+k for k in ('source','shared','marker',*MODES[1:],'joint'))


def _coordinates(rows, count):
    support = np.concatenate([a[:count] for a in rows])
    scale = np.sqrt(max(np.mean(np.sum(support**2, axis=1)), 1.e-6))
    combined = np.concatenate([support, *[a[count:] for a in rows]]) / scale
    extended = np.column_stack((combined, np.ones(len(combined))))
    return extended / np.linalg.norm(extended, axis=1, keepdims=True)


def _coefficients(k, target):
    """Solve for the intercept by eliminating one extra right-hand side."""
    penalized = k.copy(order='F')
    penalized[np.diag_indices(len(k))] += .75
    rhs = np.column_stack((target, np.ones(len(k))))
    solution = cho_solve(cho_factor(penalized, overwrite_a=True), rhs)
    intercept = solution[:, :-1].sum(0) / solution[:, -1].sum()
    weights = solution[:, :-1] - solution[:, -1:] * intercept
    residual = k @ weights + .75 * weights + intercept - target
    gap = max(abs(residual).max(), abs(weights.sum(0)).max())
    if not gap < 1.e-9:
        raise ArithmeticError('Unverified conditional count fit')
    return weights, intercept, gap


def distributions(panels, features, y, batch=128):
    """Build only the support square and bounded strips of query similarities."""
    n, count, markers = y.shape
    if (not n or not count or markers != 6 or len(panels) != n or len(features) != n or batch < 1
            or any(len(x) <= count or x.shape != (len(x), 5) or f.shape != (len(x), 64)
                   for x, f in zip(panels, features, strict=True))
            or any(not np.isfinite(a).all() for a in (y, *panels, *features))
            or any(a.min() < 0 for a in (y, *panels))):
        raise ValueError('Expected paired counts, visible queries and two feature maps')
    raw, rotated = [], []
    for x, f in zip(panels, features, strict=True):
        log = np.log1p(x.astype(float))
        z = (log-log.mean(0)) / log.std(0, ddof=1).clip(.15)
        low, high = rankdata(x, axis=0, method='min')-1, rankdata(x, axis=0, method='max')
        raw.append(np.column_stack((z, (low+high)/len(x)-1., (high-low)/len(x))))
        rotated.append(np.vstack((np.roll(f[:count], 1, axis=0), np.roll(f[count:], 1, axis=0))))
    raw, learned, rolled = (_coordinates(rows, count) for rows in (raw, features, rotated))
    sizes = np.array([len(x)-count for x in panels])
    ids = np.r_[np.repeat(np.arange(n), count), np.repeat(np.arange(n), sizes)]
    size = n*count
    target = (y[..., None] <= GRID[:-1]).reshape(size, -1).astype(float)
    estimates = np.empty((len(MODES), sizes.sum(), 6, 64))
    square = np.empty((size, size))
    gap = 0.
    for j, mode in enumerate(MODES):
        coordinates = rolled if mode == 'rotated' else learned

        def block(rows):
            linear = mode == 'linear'
            if mode != 'learned':
                k = kernel(raw[rows], raw[:size], linear)
            if mode != 'raw':
                other = kernel(coordinates[rows], coordinates[:size], linear)
                k = other if mode == 'learned' else .5*(other+k)
            if mode != 'pooled':
                k += .05*(ids[rows, None] == ids[:size])*(1.+k)
            return k

        for i in range(0, size, batch):
            rows = slice(i, min(i+batch, size))
            square[rows] = block(rows)
        weights, intercept, err = _coefficients(square, target)
        gap = max(gap, err)
        for i in range(size, len(ids), batch):
            prediction = block(slice(i, i+batch)) @ weights + intercept
            fitted, err = project(prediction.reshape(-1, 64))
            gap = max(gap, err)
            estimates[j, i-size:i-size+batch] = fitted.reshape(-1, 6, 64)
    return np.split(estimates, np.cumsum(sizes)[:-1], axis=1), float(gap)


@torch.no_grad()
def forecast(models, x, y, queries):
    if (len(models) != 2 or x.shape != (len(y), 128, 5) or y.shape != (len(x), 128, 6)
            or len(queries) != len(y) or any(not len(q) or q.shape[1:] != (5,) for q in queries)):
        raise ValueError('Expected both networks and 128 paired examples per person')
    panels, features = [], []
    gap = 0.
    for measured, counts, query in zip(x, y, queries, strict=True):
        panel = np.concatenate([measured, query])
        visible = torch.as_tensor(panel, dtype=torch.float64)[None]
        paired = torch.as_tensor(counts, dtype=torch.float64)[None]
        both = []
        for net in models:
            a, b, _, _ = net.initial(visible, paired)
            encoded = 4*torch.cat((a, b), dim=2)
            _, replayed, _, err = _source(net, visible, paired)
            torch.testing.assert_close(encoded, replayed, atol=0, rtol=0)
            gap = max(gap, err)
            both.append(encoded)
        panels.append(panel)
        features.append(torch.cat(both, dim=2)[0].numpy())
    values, err = distributions(panels, features, y)
    return values, max(gap, err)


def calibrate(base, labels, kernels, previous):
    """Reproduce the starting fit, then replace the second input in each control."""
    if kernels.shape != (len(labels), len(MODES), 128, 6, 64):
        raise ValueError('Misaligned conditional forecasts')
    original, gap = gate.fit(base, labels)
    for k in ('scale','shared','marker','joint'):
        if not np.array_equal(previous['joint_'+k], original[k]):
            raise ValueError('Study 563 coefficients do not match')
    estimates, work = {}, base.copy()
    for j, mode in enumerate(MODES):
        work[:, 1] = kernels[:, j]
        fitted, err = gate.fit(work, labels)
        gap = max(gap, err)
        estimates.update({mode+'_'+k: v for k, v in fitted.items()})
    return estimates, gap


def combine(kernels, local, coefficients):
    """Use one person's original adapted, tree and neural distributions."""
    if (kernels.shape != (len(MODES), len(local[0]), 6, 64)
            or local.shape != (3, len(local[0]), 6, 64)):
        raise ValueError('Misaligned query distributions')
    values = {'source': kernels[0]}
    for j, mode in enumerate(MODES):
        params = {k.removeprefix(mode+'_'): v for k, v in coefficients.items() if k.startswith(mode+'_')}
        combined = gate.issue(np.concatenate([local[:1], kernels[j:j+1], local[1:]]), params)
        values[mode] = combined[-1]
        if mode == 'joint':
            values['shared'], values['marker'] = combined[4:6]
    return np.stack([values[name.removeprefix('kernel_transfer_')] for name in METHODS])

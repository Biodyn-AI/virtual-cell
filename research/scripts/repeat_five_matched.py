"""Estimate within-person cell/count associations on masked paired examples."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.tree import ExtraTreeRegressor

from scripts import repeat_five_control as control
from scripts.repeat_five_component import project
from scripts.repeat_five_forest import split_values
from scripts.repeat_five_shift import features
from scripts.repeat_surface_score import GRID, WIDTHS

PRIOR = control.PILOT + control.METHODS
DIRECT = ('ridge', 'log_tree', 'cdf_tree', 'neural')
SCALED = tuple(name + '_scaled' for name in DIRECT)
NEW = DIRECT + SCALED + ('matched_half', 'matched_strong', 'matched_row', 'matched_rotate',
                         'matched_log', 'matched_smooth', 'matched_linear', 'matched_joint')
SAME = ('control_joint', *SCALED, 'matched_half', 'matched_strong', 'matched_rotate',
        'matched_log', 'matched_joint')


def visible(x, query):
    """The original query block supplies only visible-marker scaling and ranks."""
    paired = features(x, query)[0]
    all_x = np.vstack([x, query])
    ranks = (rankdata(all_x, axis=0)[:len(x)] - .5) / len(all_x)
    basis = np.column_stack((paired, np.sqrt(12)*(ranks-.5))).clip(-3, 3)
    return np.column_stack((basis, np.log1p(x.astype(float))))


def split_inputs(x, y, omit):
    """Remove hidden rows in every person before any response operation."""
    n = len(x)
    if (x.shape != (n, 128, 30) or y.shape != (n, 128, 6) or omit.shape != (n, 32)
            or omit.dtype.kind not in 'ui' or omit.min() < 0 or omit.max() >= 128
            or np.diff(np.sort(omit, axis=1), axis=1).min() < 1):
        raise ValueError('Require 32 unique held rows per person')
    index = np.arange(n)[:, None], omit
    keep = np.ones((n, 128), bool)
    keep[index] = False
    return x[keep].reshape(n, 96, 30), x[index], y[keep].reshape(n, 96, 6)


def outcome_features(y):
    """One marker at a time. Ties in a scored count bin get the same coordinates."""
    bins = np.searchsorted(GRID[:-1], y)
    logged = np.log1p(GRID)
    measured = logged[bins]
    z = ((logged - measured.mean(1, keepdims=True))
         / measured.std(1, keepdims=True).clip(min=.4)).clip(-3, 3)
    hist = np.stack([np.bincount(row, minlength=len(GRID)) for row in bins])
    u = np.sqrt(12)*((hist.cumsum(1) - .5*hist)/y.shape[1] - .5)
    zero = np.broadcast_to(GRID == 0, u.shape)
    grid = np.stack((zero, z, z.clip(0), u, (u+.8).clip(0), u.clip(0), (u-.8).clip(0)), axis=2)
    rows = grid[np.arange(len(y))[:, None], bins]
    mean = rows.mean(1, keepdims=True)
    return rows - mean, grid - mean


def objective(coef, x, z):
    """Exact pair objective with a graph Laplacian gradient, no pair-feature tensor."""
    n, m, d = x.shape
    score = (x @ coef.reshape(d, -1)) @ z.transpose(0, 2, 1)
    diag = score.diagonal(axis1=1, axis2=2)
    negative = score + score.transpose(0, 2, 1) - diag[:, :, None] - diag[:, None, :]
    # Both orientations contribute the same loss. Subtract the diagonal constant.
    size = n*m*(m-1)
    value = (np.logaddexp(0., negative).sum() - n*m*np.log(2.))/size
    weight = expit(negative)
    laplacian = weight @ z - weight.sum(2, keepdims=True)*z
    derivative = (x.transpose(0, 2, 1) @ laplacian).sum(0)*(2./size)
    return value+.0175*(coef @ coef), derivative.ravel()+.035*coef


def association(train, test, y):
    """Fit convex conditional logits and verify the largest stationarity residual."""
    mean = train.mean(1, keepdims=True)
    x, query = train-mean, test-mean
    logits, weights = [], []
    gap = 0.
    for marker in y.transpose(2, 0, 1):
        z, grid = outcome_features(marker)
        start = np.zeros(x.shape[-1]*grid.shape[-1])
        fit = minimize(objective, start, args=(x, z), jac=True, method='L-BFGS-B',
                       options={'gtol': 1e-7, 'ftol': 1e-13, 'maxiter': 500})
        _, grad = objective(fit.x, x, z)
        if not abs(grad).max() < 1e-5:
            raise ArithmeticError('Unverified assignment fit')
        gap = max(gap, float(abs(grad).max()))
        matrix = fit.x.reshape(x.shape[-1], -1)
        weights.append(matrix)
        logits.append((query @ matrix) @ grid.transpose(0, 2, 1))
    return np.stack(logits, axis=2), np.stack(weights), gap


def balance(kernel, mass):
    """Scale each positive matrix on the exact support of its target marginal."""
    if (kernel.ndim != 3 or mass.shape != (len(kernel), kernel.shape[2])
            or not np.isfinite(kernel).all() or kernel.min() <= 0
            or not np.isfinite(mass).all() or mass.min() < 0
            or np.max(abs(mass.sum(1)-1)) > 1e-12):
        raise ValueError('Require a positive kernel and probability rows')
    target = mass[..., None]
    column = target.copy()
    transposed = kernel.transpose(0, 2, 1)
    for _ in range(5000):
        row = 1./(kernel @ column)
        marginal = (transposed @ row)/kernel.shape[1]
        if abs(marginal*column-target).max() < 1e-12:
            return kernel * row * column.transpose(0, 2, 1)
        # When target mass is zero its column stays exactly zero.
        column = target / marginal
    raise ArithmeticError('Failure to match held-block marginal')


def _mass(p):
    return np.diff(p, axis=-1, prepend=0., append=1.).clip(0.)


def _cdf(kernel, anchor, row_only=False):
    """Inputs use person, cell, marker, bin order."""
    n, m, k, bins = kernel.shape
    block = kernel.transpose(0, 2, 1, 3).reshape(n*k, m, bins)
    mass = _mass(anchor).reshape(n*k, bins)
    mass /= mass.sum(1, keepdims=True)
    if row_only:
        p = block * mass[:, None]
        p /= p.sum(-1, keepdims=True)
    else:
        p = balance(block, mass)
    out = p.reshape(n, k, m, bins).transpose(0, 2, 1, 3)
    return out.cumsum(-1)[..., :-1].clip(0., 1.)


def forest(train, test, y, distribution, trees):
    """Use empirical distributions of the training rows assigned to each leaf."""
    target = split_values(y, distribution)
    total = np.zeros((len(test), 6, 64))
    events = (y[:, :, None] <= GRID[:-1]).reshape(len(y), -1).astype(float)
    inputs = np.vstack((train, test)).astype(np.float32)
    for i in range(trees):
        tree = ExtraTreeRegressor(random_state=53700+i, min_samples_leaf=6 if distribution else 4)
        tree.fit(inputs[:len(y)], target)
        leaves = tree.apply(inputs)
        ids, inverse = np.unique(leaves[:len(y)], return_inverse=True)
        means = np.zeros((len(ids), events.shape[1]))
        np.add.at(means, inverse, events)
        means /= np.bincount(inverse)[:, None]
        total += means[ids.searchsorted(leaves[len(y):])].reshape(total.shape)
    return total / trees


def neural(train, test, y, updates):
    """A shared nonlinear discriminative comparator using precisely the retained rows."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(1)
    mean, std = train.mean(0), train.std(0).clip(min=.15)
    x = torch.tensor((train-mean)/std, dtype=torch.float32)
    q = torch.tensor((test-mean)/std, dtype=torch.float32)
    bins = np.searchsorted(GRID[:-1], y)
    classes = torch.tensor(bins, dtype=torch.long)
    truth = torch.tensor(y[:, :, None] <= GRID[:-1], dtype=torch.float32)
    width = torch.tensor(WIDTHS, dtype=torch.float32)
    hist = np.stack([np.bincount(a, minlength=65) for a in bins.T])
    offset = torch.tensor(np.log(hist+.5), dtype=torch.float32)
    estimates = []
    for seed in (53701, 53702):
        torch.manual_seed(seed)
        network = nn.Sequential(nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Dropout(.1),
                                nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 6*65))
        optimizer = torch.optim.AdamW(network.parameters(), lr=.003, weight_decay=.01)
        for _ in range(updates):
            rows = torch.randint(len(x), (256,))
            logits = network(x[rows]).reshape(-1, 6, 65) + offset
            cdf = logits.softmax(-1).cumsum(-1)[..., :-1]
            score = ((cdf-truth[rows]).square() @ width).mean()
            score += .05*F.cross_entropy(logits.reshape(-1, 65), classes[rows].reshape(-1))
            optimizer.zero_grad()
            score.backward()
            optimizer.step()
        network.eval()
        with torch.no_grad():
            logits = network(q).reshape(-1, 6, 65) + offset
            estimates.append(logits.double().softmax(-1).numpy())
    return np.mean(estimates, axis=0).cumsum(-1)[..., :-1].clip(0., 1.)


def predict(train, query, y, prior, *, trees=48, updates=256):
    """Only 96 labels per person can cross this boundary, including in the controls."""
    n = len(y)
    if (n < 2 or y.shape != (n, 96, 6) or train.shape != (n, 96, 30)
            or query.shape != (n, 32, 30) or prior.shape != (n, len(PRIOR), 6, 64)
            or y.dtype.kind not in 'iu' or y.min() < 0 or np.diff(prior, axis=-1).min() < -1e-12
            or prior.min() < 0. or prior.max() > 1.
            or not all(np.isfinite(a).all() for a in (prior, train, query))):
        raise ValueError('Need 96 paired labels and 32 visible profiles per participant')
    anchor = prior[:, -1]
    x, q = train[:, :, :25], query[:, :, :25]
    audit = {}
    _, _, slope, audit['ridge'] = control.coefficients(x, y, verify=True)
    raw = anchor[:, None] + ((q-q.mean(1, keepdims=True)) @ slope).reshape(n, 32, 6, 64)
    projected, audit['projection'] = project(raw.reshape(-1, 64))
    direct = [projected.reshape(raw.shape)]
    log = np.log1p(y.astype(float))
    summary = np.column_stack((log.mean(1), log.std(1)))

    def append(block):
        extra = np.broadcast_to(summary[:, None], (*block.shape[:2], 12))
        return np.concatenate([block, extra], axis=2).reshape(-1, 42)

    args = append(train), append(query), y.reshape(-1, 6)
    for distribution in (False, True):
        direct.append(forest(*args, distribution, trees).reshape(raw.shape))
    direct.append(neural(*args, updates).reshape(raw.shape))
    adjusted = []
    for p in direct:
        # Positive filler in absent columns is immaterial, since scaling removes them.
        kernel = .99*_mass(p) + .01*_mass(anchor)[:, None]
        adjusted.append(_cdf(np.maximum(kernel, 1e-100), anchor))
    logits, coef, first = association(x, q, y)
    rotated, _, second = association(x, q, np.roll(y, 1, axis=1))
    simple, _, third = association(x[:, :, :5], q[:, :, :5], y)
    audit['gradient'] = max(first, second, third)
    audit['coef'] = coef

    def assign(scores, name='control_joint', row=False):
        return _cdf(np.exp(scores.clip(-8., 8.)), prior[:, PRIOR.index(name)], row)

    estimates = np.stack([*direct, *adjusted, assign(.5*logits), assign(1.5*logits),
                          assign(logits, row=True), assign(rotated), assign(simple),
                          assign(logits, 'smooth_joint'), assign(logits, 'control_linear'),
                          assign(logits)], axis=1)
    audit['balance'] = max(float(abs(estimates[:, NEW.index(name)].mean(1)-anchor).max())
                           for name in SAME[1:])
    if (not audit['balance'] < 1e-10 or not np.isfinite(estimates).all()
            or estimates.min() < 0. or estimates.max() > 1.
            or np.diff(estimates, axis=-1).min() < -1e-12):
        raise ArithmeticError('Invalid conditional distribution')
    return estimates, audit


def products(p, y):
    """One person's block. Return total and within-block products per marker."""
    if p.shape != (len(p), 32, 6, 64) or y.shape != (32, 6):
        raise ValueError('Expected aligned 32-cell forecasts and counts')
    error = (p-(y[:, :, None] <= GRID[:-1])).transpose(2, 0, 1, 3)
    mean = error.mean(2)

    def gram(e):
        rows = (e*np.sqrt(WIDTHS)).reshape(6, len(p), -1)
        return (rows @ rows.transpose(0, 2, 1))/32

    total = gram(error)
    centered = gram(error-mean[:, :, None])
    between = (mean*WIDTHS) @ mean.transpose(0, 2, 1)
    np.testing.assert_allclose(total-centered, between, rtol=0., atol=1e-11)
    return total, centered

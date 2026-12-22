"""Nested 64-to-32 source inference and 96-row calibration of four count forecasts."""
import numpy as np
import torch

from scripts import repeat_five_gating as gate
from scripts import repeat_five_cumulative as ordinal
from scripts import repeat_five_retrieval as retrieval
from scripts.repeat_five_grid import overlap_check
from scripts.repeat_surface_score import GRID

METHODS = gate.METHODS[3:9] + ('transfer_family', 'transfer_joint')


def reduced(x, y, order, h, j):
    """Models see the 64 measured rows and j's 32 profiles. They do not see h."""
    n = len(y)
    if (h not in range(4) or j not in range(4) or j == h or order.shape != (4, n, 32)
            or x.shape != (n, 128, 5) or y.shape != (n, 128, 6) or order.dtype.kind not in 'ui'
            or not np.all(np.sort(order.transpose(1, 0, 2).reshape(n, 128)) == np.arange(128))):
        raise ValueError('Require a simultaneous two-block holdout and full partition')
    keep = np.ones((n, 128), bool)
    participant = np.arange(n)[:, None]
    keep[participant, np.column_stack((order[h], order[j]))] = False
    visible = np.concatenate((x[keep].reshape(n, 64, 5), x[participant, order[j]]), axis=1)
    return torch.as_tensor(visible, dtype=torch.float64), torch.as_tensor(
        y[keep].reshape(n, 64, 6), dtype=torch.float64)


def _source(net, x, y):
    """Study 501 initial maps with exactly 16 ordered summaries for either support size."""
    n = y.shape[1]
    stride = n//16
    summary = y.sort(1).values[:, stride-1::stride].flatten(1).log1p()/4.
    mid, tie = ordinal.ranks(x)
    log = x.log1p()
    mean = log.mean(1, keepdim=True)
    sd = log.std(1, keepdim=True).clamp_min(.15)
    shifted = log-mean
    positive = (x > 0).to(x.dtype).mean(1, keepdim=True)
    z = torch.cat((log/4, shifted, shifted/sd, ordinal.center(shifted, 2), mid*2-1, tie,
                   mean.expand_as(x)/4, sd.expand_as(x), positive.expand_as(x),
                   summary[:, None].expand(-1, x.size(1), -1)), dim=2)
    h = net.start(z)
    h = h+net.blocks[0](h)
    h = h+net.pool(torch.cat((h.mean(1, keepdim=True), h.std(1, keepdim=True)), 2))
    for layer in net.blocks[1:]:
        h = h+layer(h)
    h = net.norm(h)
    a, b = (.25*net.maps(h).tanh()).chunk(2, dim=2)
    initial = .3*net.head(h).reshape(len(x), x.shape[1], 6, 16)
    labels = ordinal.bins(y)[0]
    support = a[:, :n], b[:, :n], initial[:, :n], labels
    common, local, history = net.update(*support, 3)
    gap = ordinal.replay(net, *support, history)
    change = a[:, n:] @ common + b[:, n:] @ local
    logits = initial[:, n:]+change.reshape_as(initial[:, n:])
    return logits, 4*torch.cat((a, b), dim=2), labels, gap


@torch.no_grad()
def adapter(nets, x, y):
    """Reconstruct frozen source-only G and R without changing any trained module."""
    n = y.size(1)
    if (len(nets) != 4 or n not in (64, 96) or y.shape != (len(x), n, 6)
            or x.shape != (len(y), n+32, 5) or y.dtype != torch.float64 or x.dtype != y.dtype
            or not torch.isfinite(y).all() or y.min() < 0
            or not torch.isfinite(x).all() or x.min() < 0):
        raise ValueError('Require exactly 64 or 96 measured rows and 32 visible profiles')
    gap = 0.
    outputs = []
    for i, net in enumerate(nets):
        logits, features, labels, error = _source(net, x, y)
        gap = max(gap, error)
        if i < 2:
            outputs.append(logits)
            continue
        p = logits.softmax(-1)
        base = retrieval.starting_weights(p, labels)
        prob = base * net.compatibility(features, y).exp()
        cdf = retrieval.distribution(prob/prob.sum(-1, keepdim=True), y)
        for k in (0, len(y)-1):
            sl = slice(k, k+1)
            row, error = retrieval._check_row(net, features[sl], p[sl], labels[sl], y[sl])
            gap = max(gap, error, float((row['joint']-cdf[k]).abs().max()))
        outputs.append(cdf)
    density = (.5*(outputs[0]+outputs[1])).softmax(-1)
    grid = torch.as_tensor(GRID)
    log = grid.to(y.dtype).log1p()
    prior = .5*(log[:-1]+log[1:])/log[-1]
    level = ((y[..., None] <= grid[:-1]).sum(1)+.25*prior)/(n+.25)
    coverage = (16*level[:, :, None, :]-torch.arange(16)[:, None]).clamp(0, 1)
    g = (density.transpose(1, 2) @ coverage).transpose(1, 2)
    for k in (0, len(y)-1):
        gap = max(gap, overlap_check(density[k].numpy(), y[k].numpy(), g[k].numpy()))
    estimates = torch.stack((g, .5*(outputs[2]+outputs[3])), 1).numpy()
    if not gap < 1e-9 or not gate.valid(estimates):
        raise ArithmeticError('Unverified source equations or invalid probabilities')
    return estimates.clip(0., 1.), gap


def family(rows, labels):
    """Return one shrunken weight on the transferred family per marker."""
    g, r, t, n = np.moveaxis(rows, 2, 0)
    local = .5*(t+n)
    delta = .5*(g+r)-local
    curvature = ((delta**2)@gate.WIDTH).mean(0)
    scale = (.25*curvature).clip(min=1e-6)
    rhs = ((delta*((labels[..., None] <= GRID[:-1])-local))@gate.WIDTH).mean(0)
    w = ((rhs+.25*scale)/(curvature+.5*scale)).clip(0, 1)
    gradient = 2*(curvature*w-rhs)+scale*(w-.5)
    if np.max(abs(w-(w-gradient).clip(0, 1))) > 1e-11:
        raise ArithmeticError('Invalid constrained two-family optimum')
    return w


def fit(p, y):
    """Use the original 541 solves, with three inner 32-cell blocks, ordered G,R,T,N."""
    n = len(y)
    if (n < 1 or p.shape != (n, 4, 96, 6, 64) or y.shape != (n, 96, 6)
            or not np.isfinite(y).all() or y.min() < 0 or not gate.valid(p)):
        raise ValueError('Need 96 inner cases per participant in the prescribed forecast order')
    rows = p.transpose(0, 2, 3, 1, 4).reshape(-1, 6, 4, 64)
    labels = y.reshape(-1, 6)
    distances = gate.distances(rows)
    scale = distances.mean(0).clip(min=1e-6)
    uv = gate.coordinates(distances, scale)
    rolled = np.roll(uv.reshape(n, 96, 6, 2), 1, axis=1).reshape(uv.shape)
    shared, gap = gate.solve(rows.reshape(-1, 4, 64), labels.ravel(), np.ones((labels.size, 1)),
                             np.full(4, .25), .05)
    fitted = {'scale':scale, 'shared':shared, 'family':family(rows, labels)}
    for key in ('marker', 'rotated', 'within', 'between', 'joint'):
        weights = []
        for j in range(6):
            if key == 'marker':
                a, prior, penalty = np.ones((len(rows), 1)), shared[0], .25
            else:
                a = (gate.memberships(rolled[:, j], 'joint') if key == 'rotated'
                     else gate.memberships(uv[:, j], key))
                prior, penalty = fitted['marker'][j, 0], .5
            w, error = gate.solve(rows[:, j], labels[:, j], a, prior, penalty)
            gap = max(gap, error)
            weights.append(w)
        fitted[key] = np.stack(weights)
    return fitted, gap


def predict(p, weights):
    """Use the unmodified study 541 outputs plus the analytic two-family control."""
    if p.shape != (len(p), 4, 32, 6, 64):
        raise ValueError('Need a full outer block in G,R,T,N order')
    controls = np.stack([gate.issue(rows, weights)[3:] for rows in p])
    w = weights['family'][:, None]
    simpler = w*p[:, :2].mean(1)+(1-w)*p[:, 2:].mean(1)
    out = np.concatenate((controls[:, :-1], simpler[:, None], controls[:, -1:]), axis=1)
    if not gate.valid(out):
        raise ArithmeticError('Invalid conditional distributions')
    return out.clip(0., 1.)

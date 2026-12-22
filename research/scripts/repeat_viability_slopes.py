"""Model four contrasts of the visible corner departures in viability grids."""
from math import log

import numpy as np
import torch
from torch import nn

from scripts.repeat_viability_corners import (MISSING, SWAP_MISSING, SWAP_OBSERVED,
                                               bilinear, coordinate, corners, hidden, product)
from scripts.repeat_viability_joint import weights


REFITS = ('shared', 'level', 'no_level', 'no_cross', 'rank', 'no_curve', 'no_bias',
          'direct', 'conditional')
CONTROLS = ('fixed', *REFITS[:-1], 'rotated')
CONTRASTS = np.array([[1., 1., 1., 1.], [-1., -1., 1., 1.],
                      [-1., 1., -1., 1.], [1., -1., -1., 1.]])
RANK = np.stack(np.unravel_index(MISSING, (3, 3)), axis=-1)-1
INITIAL = np.array([.85, .65, .65, .5])


def design(x, observed, scope):
    """36 features of the ten measured wells in both axis orders, original first."""
    if (np.shape(x) != (len(x), 2, 3) or not len(x) or np.shape(observed) != (len(x), 4)
            or np.shape(scope) != (len(x),) or not np.isin(scope, [0., .5, 1.]).all()
            or not np.isfinite(x).all() or not np.isfinite(observed).all()):
        raise ValueError('Require two triples, four visible corners and a reporting flag')
    singles = np.concatenate((x, x[:, ::-1])).astype(float)
    measured = np.concatenate((observed, observed[:, SWAP_OBSERVED]))
    start = product(singles)
    departures = measured-corners(start)
    coefficients = departures @ CONTRASTS.T/4.
    low, middle, high = singles.transpose(2, 0, 1)
    return np.column_stack((
        (singles.reshape(-1, 6)-75.)/50., (measured-75.)/50., departures/20.,
        coefficients/20., np.abs(coefficients)/20., (hidden(start)-75.)/50.,
        (low-high)/50., (low-2.*middle+high)/25., 2.*coordinate(singles, 'effect')-1.,
        np.exp(-np.abs(singles.max(axis=2)-100.)/10.), 2.*np.tile(scope, 2)-1.))


def network():
    net = nn.Sequential(nn.Linear(36, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(),
                        nn.Linear(24, 40)).double()
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def _inputs(x, measured, scope):
    features = design(x, measured, scope)
    singles = np.concatenate((x, x[:, ::-1])).astype(float)
    start = product(singles)
    linear = (bilinear(singles, 'rank')*corners(start)[:, None, :]).sum(2)
    return tuple(torch.as_tensor(v, dtype=torch.float64) for v in (
        features, hidden(start), linear-hidden(start), RANK, np.log(INITIAL/(1.25-INITIAL))))


def _response(inputs, logits, mode):
    features, base, curve, rank, intercept = inputs
    if mode == 'direct':
        return base+25.*logits[:, :, 7]

    # Endpoints stay fixed. Only intermediate coordinates may move.
    mid = features[:, None, 31:33]+.25*torch.tanh(logits[:, :, 4:6])
    location = rank if mode == 'rank' else torch.where(rank == 0., mid.clamp(-1., 1.), rank)
    u, v = location.unbind(-1)
    m, a, b, c = (20.*features[:, None, 14:18]).unbind(-1)
    gates = 1.25*torch.sigmoid(logits[:, :, :4]+intercept)
    if mode == 'shared':
        gates = gates[:, :, :1].expand_as(gates)
    w0, w1, w2, w3 = gates.unbind(-1)
    value = base if mode == 'no_level' else base+w0*m
    if mode != 'level':
        value = value+w1*u*a+w2*v*b
        if mode != 'no_cross':
            value = value+w3*u*v*c
    if mode != 'no_curve':
        value = value+torch.sigmoid(logits[:, :, 6]-log(4.))*curve
    if mode != 'no_bias':
        value = value+5.*torch.tanh(logits[:, :, 7])
    return value


def _symmetric(inputs, logits, mode):
    a, b = _response(inputs, logits, mode).chunk(2)
    return .5*(a+b[:, SWAP_MISSING])


def fit(x, grid, scope, pairs, mode, *, seeds=range(5690, 5696),
        snapshots=(135, 150, 165, 180)):
    """Learn only on complete training grids. Return detached snapshots for replay."""
    if (mode not in REFITS or grid.shape != (len(x), 3, 3) or not np.isfinite(grid).all()
            or len(pairs) != len(x) or not snapshots or min(snapshots) < 1):
        raise ValueError('Require a refit mode and aligned finite training grids')
    inputs = _inputs(x, corners(grid), scope)
    truth = torch.as_tensor(hidden(grid), dtype=torch.float64)
    mass = torch.as_tensor(weights(pairs, scope), dtype=torch.float64)
    states = []
    for seed in seeds:
        torch.manual_seed(seed)
        net = network()
        optimizer = torch.optim.AdamW(net.parameters(), lr=.006, weight_decay=.01)
        for step in range(1, max(snapshots)+1):
            if step == 121:
                optimizer.param_groups[0]['lr'] = .0015
            optimizer.zero_grad(set_to_none=True)
            logits = net(inputs[0]).reshape(-1, 5, 8)
            error = _symmetric(inputs, logits, mode)-truth
            loss = mass @ torch.sqrt(error.square()+1.).mean(1)+.03*logits.square().mean()
            loss.backward()
            optimizer.step()
            if step in snapshots:
                states.append({k: v.clone() for k, v in net.state_dict().items()})
    return states


@torch.no_grad()
def predict(x, observed, scope, states, mode='conditional'):
    """Only the ordered measurements and the anonymous reporting flag are visible."""
    if mode not in (*CONTROLS, 'conditional') or bool(states) == (mode == 'fixed'):
        raise ValueError('Require a known prediction mode with the corresponding states')
    if mode == 'rotated':
        start = corners(product(x.astype(float)))
        observed = start+(observed-start)[:, ::-1]
    inputs = _inputs(x, observed, scope)
    if mode == 'fixed':
        logits = torch.zeros((2*len(x), 5, 8), dtype=torch.float64)
        forecast = _symmetric(inputs, logits, mode).numpy()
    else:
        net = network()
        forecast = np.zeros((len(x), 5))
        for state in states:
            net.load_state_dict(state)
            logits = net(inputs[0]).reshape(-1, 5, 8)
            forecast += _symmetric(inputs, logits, mode).numpy()
        forecast /= len(states)
    if not np.isfinite(forecast).all():
        raise ValueError('Nonfinite viability estimate')
    return np.clip(forecast, 0., np.where(np.asarray(scope)[:, None] == 0., 100., np.inf))

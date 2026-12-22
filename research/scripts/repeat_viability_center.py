"""Predict the eight remaining positions when the central combination is measured."""
import numpy as np
import torch
from torch import nn

from scripts.repeat_viability_joint import _features, weights


def outside(grid):
    """Exclude the input position entirely, including from the training objective."""
    if grid.shape[-2:] != (3, 3):
        raise ValueError('Expected three by three grids')
    return grid.reshape(*grid.shape[:-2], 9)[..., [0, 1, 2, 3, 5, 6, 7, 8]]


def prior(mono, center, screens, mode):
    """Share a center discrepancy most where single-agent responses change least."""
    if (mode not in ('blind', 'uniform', 'residual', 'local') or center.shape != (len(mono),)
            or not np.isfinite(center).all()):
        raise ValueError('Require a known rule and one finite center per grid')
    start, features = _features(mono, screens, 'joint')
    middle = start[:, 1, 1, None, None]
    observed = torch.as_tensor(center.copy(), dtype=start.dtype)[:, None, None]/100.
    change = np.abs(mono-mono[:, :, 1:2])
    distance = torch.tensor(change[:, 0, :, None]+change[:, 1, None, :], dtype=start.dtype)/100.
    weight = torch.exp(-2.*distance)
    gap = observed-middle
    extra = torch.stack(torch.broadcast_tensors(observed-.75, middle-.75, gap, distance, weight), -1)
    if mode == 'blind':
        extra[..., 0] = 0.
        extra[..., 2] = 0.
    if mode in ('uniform', 'local'):
        start = start+gap/3.*(weight if mode == 'local' else 1.)
    return start, torch.cat([features, extra.expand(2, *extra.shape)], -1)


def _net():
    net = nn.Sequential(nn.Linear(21, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def _forward(net, start, features):
    return start+.25*net(features).squeeze(-1).mean(0)


def fit(mono, grid, pairs, screens, mode='local', *, steps=180, seeds=(3200, 3201, 3202, 3203)):
    if (grid.shape != (len(mono), 3, 3) or not np.isfinite(grid).all()
            or np.shape(pairs) != (len(mono),) or not seeds or steps < 1):
        raise ValueError('Require aligned grids, pair labels and a positive training schedule')
    inputs = prior(mono, grid[:, 1, 1], screens, mode)
    target = torch.tensor(outside(grid)/100., dtype=torch.float32)
    mass = torch.tensor(weights(pairs, screens), dtype=torch.float32)
    states = []
    with torch.random.fork_rng(devices=[]):
        for seed in seeds:
            torch.manual_seed(seed)
            net = _net()
            optimizer = torch.optim.AdamW(net.parameters(), lr=.006, weight_decay=.01)
            for _ in range(steps):
                error = outside(_forward(net, *inputs))-target
                cost = torch.sqrt(error.square()+.01**2).mean(1)
                optimizer.zero_grad()
                (mass @ cost).backward()
                optimizer.step()
            states.append({k: v.numpy().copy() for k, v in net.state_dict().items()})
    return states


def predict(states, mono, center, screens, mode='local'):
    """Return pre-bound estimates. The center output is never used in a score."""
    inputs = prior(mono, center, screens, mode)
    estimates = []
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        net = _net()
        for state in states:
            net.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
            estimates.append(_forward(net, *inputs).numpy().astype(float)*100.)
    return np.mean(estimates, axis=0)

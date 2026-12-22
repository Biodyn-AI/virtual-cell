"""One residual network across reporting conventions, with a balance control."""
import numpy as np
import torch
from torch import nn

from scripts.repeat_viability_screen_rule import classify
from scripts.repeat_viability_transfer import references


def weights(pairs, screens, balance=True):
    """Equal mass per screen, then per pair in it, then per acquired grid."""
    if np.shape(screens) != (len(pairs),) or not len(pairs):
        raise ValueError('Require a screen and pair per grid')
    _, group = np.unique(screens, return_inverse=True)
    if not balance:
        group.fill(0)
    out = np.empty(len(pairs))
    for k in np.unique(group):
        mask = group == k
        _, index, n = np.unique(np.asarray(pairs)[mask], return_inverse=True, return_counts=True)
        out[mask] = 1./(len(n)*n[index])
    return out/out.sum()


def _features(mono, screens, mode):
    if (mode not in ('joint', 'no_indicator', 'no_excess', 'equal_pair', 'neither')
            or np.shape(screens) != (len(mono),)):
        raise ValueError('Require a known control and aligned screens')
    ref = references(mono)
    start = ref['isotonic']/100.
    if mode not in ('no_excess', 'neither'):
        start += (ref['product']-ref['bounded'])/150.
    scope = np.zeros(len(mono))
    if mode not in ('no_indicator', 'neither'):
        for label in np.unique(screens):
            mask = np.asarray(screens) == label
            scope[mask] = classify(mono[mask])-.5

    def ordered(x, base):
        features = np.empty((*base.shape, 16), dtype=np.float32)
        features[..., :6] = x.reshape(len(x), 1, 1, 6)/100.-.75
        features[..., 6] = x[:, 0, :, None]/100.-.75
        features[..., 7] = x[:, 1, None, :]/100.-.75
        features[..., 8] = base-.75
        features[..., 9:12] = np.eye(3)[:, None]
        features[..., 12:15] = np.eye(3)[None, :]
        features[..., 15] = scope[:, None, None]
        return features

    direct = ordered(mono, start)
    reverse = ordered(mono[:, ::-1], start.transpose(0, 2, 1)).transpose(0, 2, 1, 3)
    return torch.tensor(start, dtype=torch.float32), torch.from_numpy(np.stack([direct, reverse]))


def _network():
    net = nn.Sequential(nn.Linear(16, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def fit(mono, grid, pairs, screens, mode='joint', *, steps=180, seeds=(3150, 3151, 3152, 3153)):
    """Fit once, returning only tables of numerical parameters for safe storage."""
    if (grid.shape != (len(mono), 3, 3) or not np.isfinite(grid).all()
            or np.shape(pairs) != (len(mono),) or steps < 1 or not seeds):
        raise ValueError('Require aligned complete training examples and positive training schedule')
    base, features = _features(mono, screens, mode)
    mass = torch.tensor(weights(pairs, screens, balance=mode != 'equal_pair'), dtype=torch.float32)
    target = torch.tensor(grid/100., dtype=torch.float32)
    states = []
    with torch.random.fork_rng(devices=[]):
        for seed in seeds:
            torch.manual_seed(seed)
            net = _network()
            optimizer = torch.optim.AdamW(net.parameters(), lr=.006, weight_decay=.01)
            for _ in range(steps):
                residual = base + .25*net(features).squeeze(-1).mean(0) - target
                cost = torch.sqrt(residual.square()+.01**2).mean((1, 2))
                optimizer.zero_grad()
                (mass @ cost).backward()
                optimizer.step()
            states.append({k: v.numpy().copy() for k, v in net.state_dict().items()})
    return states


def predict(states, mono, screens, mode='joint'):
    """Apply the shared parameters to one or more complete screens, before bounding."""
    base, features = _features(mono, screens, mode)
    estimates = []
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        net = _network()
        for state in states:
            net.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
            raw = base + .25*net(features).squeeze(-1).mean(0)
            estimates.append(raw.numpy().astype(float)*100.)
    return np.mean(estimates, axis=0)

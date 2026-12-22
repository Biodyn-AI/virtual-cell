"""Neural forecasts from six visible channels and retrieval at a fixed 10% budget."""
from itertools import combinations

import numpy as np
import torch

from scripts import repeat_percentile_score as score
from scripts.repeat_percentile_learning import ARMS, Network, SEEDS, digest


def load(folder):
    models = {k: [] for k in ARMS}
    for seed in SEEDS:
        path = folder / f'ordinal_{seed}.pt'
        if digest(path) != path.with_suffix('.sha256').read_text().split()[0]:
            raise ValueError('Different model weights')
        states = torch.load(path, weights_only=True, map_location='cpu')
        if set(states) != set(ARMS):
            raise ValueError('Different model set')
        for k, nets in models.items():
            net = Network(k)
            net.load_state_dict(states[k])
            nets.append(net.eval())
    return models


@torch.inference_mode()
def neural(models, x):
    """No ID, cohort, paired example or outcome column is needed."""
    if (x.ndim != 2 or x.shape[1] != 6 or len(x) < 2 or x.dtype.kind not in 'ui' or x.min() < 0
            or set(models) != set(ARMS) or any(len(nets) != 2 for nets in models.values())):
        raise ValueError('Expected six visible counts per cell and two models per arm')
    cells = torch.tensor(x, dtype=torch.float32)[None]
    return {k: torch.stack([net(cells)[0][0] for net in models[k]]).double().mean(0).numpy()
            for k in ('direct', 'flat', 'natural', 'ordinal')}


def retrieval(forecasts, y, labels):
    """Rank each probability mixture, then check against a sorted decile with fractional ties."""
    target = score.percentile(y)
    n = len(y)
    mass = n / 10

    def loss(p):
        error = 1-score.retrieval(p, y)
        # Reconstruct the selected sum by sorting, replacing tied cells at the
        # cutoff with the mean truth in the entire tied group.
        rank = np.argsort(-p, axis=0)
        boundary = int(np.ceil(mass))-1
        tied = p == np.take_along_axis(p, rank[[boundary]], axis=0)
        averaged = np.where(tied, (target*tied).sum(0)/tied.sum(0), target)
        ordered = np.take_along_axis(averaged, rank, axis=0)
        selected = ordered[:boundary].sum(0) + (mass-boundary)*ordered[boundary]
        np.testing.assert_allclose(error, 1-selected/mass, rtol=0., atol=2e-12)
        return error

    rivals = list(forecasts)[:-1]
    bank = {k: loss(forecasts[k]) for k in rivals}
    for tag, w in (('', .5), ('25:', .25), ('75:', .75)):
        for a, b in combinations(rivals, 2):
            bank[tag+a+'+'+b] = loss(w*forecasts[a] + (1.-w)*forecasts[b])
    nominee = next(reversed(forecasts))
    bank[nominee] = loss(forecasts[nominee])
    if list(bank) != labels:
        raise ValueError('Different mixture labels')
    return np.column_stack(list(bank.values()))

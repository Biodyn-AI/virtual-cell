"""Estimate a complete 72-hour viability grid using six matched single-agent readings."""
import numpy as np
import torch
from torch import nn

from scripts.repeat_nci_surface_shape import decreasing


def _check(mono):
    x = np.asarray(mono, dtype=float)
    if x.ndim != 3 or x.shape[1:] != (2, 3) or not len(x) or not np.isfinite(x).all():
        raise ValueError('Require two finite, ordered single-drug triples')
    return x


def references(mono):
    """Untrained estimators in percentage points, without modifying source measurements."""
    x = _check(mono)
    a, b = x[:, 0, :, None], x[:, 1, None, :]
    smooth = decreasing(x).clip(0, 100)
    low, high = smooth[:, 0, :, None], smooth[:, 1, None, :]
    return dict(product=a*b/100., minimum=np.minimum(a, b), addition=(a+b-100.).clip(0, 100),
                bounded=a.clip(0, 100)*b.clip(0, 100)/100., isotonic=low*high/100.,
                smooth_min=np.minimum(low, high), vehicle=np.full((len(x), 3, 3), 100.))


def base_grid(x, mode):
    """Starting survival fractions. Project each triple independently using the min-max formula."""
    if mode == 'constant':
        return x.new_full((len(x), 3, 3), .75)
    if mode == 'isotonic':
        a, b, c = x.unbind(-1)
        mean = x.mean(-1)
        first = torch.maximum(torch.maximum(a, (a+b)/2), mean)
        last = torch.minimum(torch.minimum(c, (b+c)/2), mean)
        # Least-squares projection preserves the sum, prior to bounding.
        x = torch.stack((first, x.sum(-1)-first-last, last), -1).clamp(0, 1)
    elif mode != 'product':
        raise ValueError('Unknown starting grid')
    return x[:, 0, :, None] * x[:, 1, None, :]


class Correction(nn.Module):
    """Use one residual function for all nine positions in both drug orders."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(15, 48), nn.SiLU(), nn.Linear(48, 24),
                                    nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        self.register_buffer('indices', torch.eye(3))

    def forward(self, x, mode):
        start = base_grid(x, mode)
        batch = len(x)
        row = self.indices[:, None].expand(batch, 3, 3, 3)
        column = row.transpose(1, 2)
        left = x[:, 0, :, None].expand_as(start)
        right = x[:, 1, None, :].expand_as(start)

        def evaluate(values, a, b, i, j):
            curves = values.reshape(batch, 1, 1, 6).expand(batch, 3, 3, 6)
            levels = torch.stack((a, b, start), -1)
            inputs = torch.cat((curves-.75, levels-.75, i, j), -1)
            return self.layers(inputs).squeeze(-1)

        direct = evaluate(x, left, right, row, column)
        transposed = evaluate(x.flip(1), right, left, column, row)
        return start + .25*(direct+transposed)/2.


def learn(mono, grid, pairs, query, *, mode='isotonic', corrupt=True,
          steps=180, seeds=(3060, 3061, 3062, 3063), scale=None):
    """Fit on a single source. The receiving laboratory supplies only single-drug triples."""
    x, q = map(_check, (mono, query))
    if scale is not None:
        if corrupt:
            raise ValueError('Scale experiments replace the independent noise model')
        from scripts.repeat_viability_scale import augment
    if (grid.shape != (len(x), 3, 3) or not np.isfinite(grid).all()
            or np.shape(pairs) != (len(x),) or not seeds or steps < 1):
        raise ValueError('Require complete source grids and pair identities')
    _, codes, counts = np.unique(pairs, return_inverse=True, return_counts=True)
    weights = torch.tensor(1./counts[codes], dtype=torch.float32)
    weights /= weights.sum()
    train, target, test = [torch.tensor(np.ascontiguousarray(v), dtype=torch.float32)/100.
                           for v in (x, grid, q)]
    estimates = []
    for seed in seeds:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            predictor = Correction()
            optimizer = torch.optim.AdamW(predictor.parameters(), lr=.006, weight_decay=.01)
            for _ in range(steps):
                inputs, labels = train, target
                if scale is not None:
                    inputs, labels = augment(train, target, scale)
                elif corrupt:
                    noisy, bounded = torch.rand(2, len(x), 1, 1) < .5
                    inputs = inputs + noisy*.05*torch.randn_like(inputs)
                    inputs = torch.where(bounded, inputs.clamp(0, 1), inputs)
                residual = predictor(inputs, mode) - labels
                cost = torch.sqrt(residual.square()+.01**2).mean((1, 2))
                optimizer.zero_grad()
                (weights @ cost).backward()
                optimizer.step()
            with torch.no_grad():
                estimates.append(predictor(test, mode).numpy().astype(float)*100.)
    return np.mean(estimates, axis=0)

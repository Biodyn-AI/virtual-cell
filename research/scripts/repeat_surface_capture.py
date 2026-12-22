"""Learn missing marker distributions from simulated recapture of historical blood cells."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.repeat_surface_network import GRID, ReferenceBlock


def cell_signals(sample):
    """Estimate protein-positive states from complete development cells within one specimen."""
    from sklearn.neighbors import NearestNeighbors
    logged = np.log1p(sample.astype('float32'))
    relative = logged - np.median(logged - np.median(logged, axis=0), axis=1, keepdims=True)
    z = (relative - relative.mean(0)) / np.maximum(relative.std(0), .3)
    neighbors = NearestNeighbors(n_neighbors=12, algorithm='brute').fit(z).kneighbors(z, return_distance=False)
    smooth = .25 * relative + .75 * relative[neighbors].mean(1)
    low, high = np.quantile(smooth, [.32, .975], axis=0)
    return ((smooth - low) / np.maximum(.7, high - low)).clip(-.8, 1.4).astype('float32')


def remeasure(states):
    """Simulate both ambient counts and cell-specific antibody capture."""
    b, n, d = states.shape
    device = states.device

    def noise(rows, cols):
        return torch.randn(b, rows, cols, device=device)

    brightness = .6 * noise(1, 1)
    background = (1.7 + .75 * noise(1, d) + brightness).clamp(.05, 4.)
    gate = torch.sigmoid((states - .45 + .12 * noise(1, d)) * 11.)
    contrast = (2.65 + 1.2 * noise(1, d)).clamp(0, 5.)
    signal = (.62 * states + .38 * gate).clamp(0, 1.2)
    # Some cells are positive for more than one surface-associated state.
    signal = signal + .045 * torch.bmm(gate, noise(d, d))
    signal = signal + .05 * noise(n, d)
    load = noise(n, 1) * (.36 + .14 * noise(1, 1))
    binding = noise(n, 1) * (.22 + .18 * noise(1, d))
    ambient = background + binding
    specific = (background + contrast * signal).clamp(.01, 8.7).expm1() - background.expm1()
    intensity = ambient.clamp(.01, 6.).expm1() + specific.clamp_min(0.)
    return torch.poisson(intensity * (load + .13 * noise(n, d)).exp())


def antibody_counts(states):
    """Draw specific and nonspecific antibody signals with partially shared efficiency."""
    b, n, d = states.shape
    device = states.device

    def noise(rows, cols):
        return torch.randn(b, rows, cols, device=device)

    # Estimate relative marker contrast from the historical positive populations.
    # A weakly separated marker need not be strongly reactive in the next assay.
    separation = (states.quantile(.95, dim=1, keepdim=True)
                  - states.quantile(.5, dim=1, keepdim=True)).clamp(0., 1.)
    background = (1.7 + .75 * noise(1, d) + .55 * noise(1, 1)).clamp(.05, 4.)
    contrast = (.45 + 2.9 * separation + 1.05 * noise(1, d)).clamp(.05, 5.)
    activation = torch.sigmoid((states - .45 + .1 * noise(1, d)) * 14)
    expression = .6 * states + .4 * activation + .05 * torch.bmm(activation, noise(d, d))
    # A random combination of the historical state profiles contributes shared
    # nonspecific binding, in addition to independent fluctuations in yield.
    state_factor = torch.bmm(activation, noise(d, 1)) / 3
    capture = (.42 + .17 * noise(1, 1)) * noise(n, 1)
    binding = (.26 * noise(n, 1) + .25 * state_factor) * (.8 + .5 * noise(1, d))
    tag = (background + contrast * expression).clamp(.01, 8.5).expm1()
    positive = (tag - background.expm1()).clamp_min(0.)
    ambient = background.expm1() * binding.exp()
    efficiency = (capture + .21 * noise(n, d)).exp()
    return torch.poisson((ambient + positive * (.23 * noise(n, 1)).exp()) * efficiency)


class CaptureEstimator(nn.Module):
    """Estimate a smooth distribution without restricting support to the local exemplars."""

    def __init__(self, head='categorical'):
        super().__init__()
        self.head = head
        self.project = nn.Linear(75, 192)
        self.blocks = nn.ModuleList(ReferenceBlock(192) for _ in range(5))
        outputs = {'categorical': len(GRID), 'mixture': 12}[head]
        self.output = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 7 * outputs))
        self.register_buffer('threshold', torch.tensor(np.log(1.5 + GRID[:-1]), dtype=torch.float),
                             persistent=False)

    def forward(self, reference, query):
        n = reference.shape[1]
        logged = torch.log1p(reference)
        center = logged.mean(dim=1, keepdim=True)
        scale = logged.std(dim=1, keepdim=True).clamp_min(.23)
        inputs = torch.log1p(query)
        known = torch.cat((logged / 4, (logged - center) / scale), dim=-1)
        missing = torch.cat((F.pad(inputs / 4, (0, 7)),
                             F.pad((inputs - center[:, :, :20]) / scale[:, :, :20], (0, 7))), dim=-1)
        both = torch.cat((F.pad(known, (0, 1), value=1), F.pad(missing, (0, 1))), dim=1)
        deviation = torch.cat((logged[:, :, :20], inputs), dim=1) - center[:, :, :20]
        residual = deviation - deviation.median(dim=-1, keepdim=True).values
        cells = self.project(torch.cat((both, residual), dim=-1))
        for layer in self.blocks:
            cells = layer(cells, n)
        logits = self.output(cells[:, n:]).reshape(len(cells), query.shape[1], 7, -1)
        if self.head == 'mixture':
            # A mixture of logistic distributions in local log-count units lets the
            # model represent both antibody-negative and multiple positive states.
            weight, offset, raw_width = logits.float().chunk(3, dim=-1)
            unit = scale[:, :, 20:, None]
            location = center[:, :, 20:, None] + offset * unit
            width = .035 + F.softplus(raw_width) * unit
            mass = ((self.threshold - location[..., None]) / width[..., None]).sigmoid()
            return (mass * weight.softmax(-1)[..., None]).sum(-2).clamp(0, 1)
        return logits.float().softmax(-1).cumsum(-1)[..., :-1].clamp(0, 1)

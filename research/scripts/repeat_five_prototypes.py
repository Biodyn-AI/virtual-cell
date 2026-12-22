"""Use joint protein profiles to estimate a distribution of latent cell types."""
import torch
from torch import nn

from scripts.repeat_five_cumulative import Cumulative
from scripts.repeat_five_transfer_gate import _source
from scripts.repeat_percentile_learning import ranks


METHODS = ('prototype_source', 'prototype_marker', 'prototype_disabled', 'prototype_local',
           'prototype_pooled', 'prototype_rotated', 'prototype_first', 'prototype_joint')


def summaries(z, membership, mode):
    """Shrink both raw moments, retaining variation between people in the result."""
    mass = membership.sum(1).unsqueeze(-1)
    totals = membership.transpose(1, 2) @ torch.cat((z, z.square()), -1)
    shared = totals.sum(0, keepdim=True)/mass.sum(0, keepdim=True)
    if mode == 'local':
        moments = totals/mass
    elif mode == 'pooled':
        moments = shared.expand_as(totals)
    else:
        moments = (totals+8*shared)/(mass+8)
    mean, second = moments.chunk(2, dim=-1)
    return mean, (second-mean.square()).clamp_min(.03)


def posterior(z, membership, mean, variance, scale):
    """Use the person's component proportions as the prior on every visible query."""
    distance = (z[:, :, None]-mean[:, None]).square()/variance[:, None]
    density = -.5*(distance+variance[:, None].log()).sum(-1)
    return (scale*density+membership.sum(1).log()[:, None]).softmax(-1)


def profiles(probability, membership, labels):
    """Mix the six marginal histograms for each component."""
    normalized = membership/membership.sum(1, keepdim=True)
    hist = normalized.transpose(1, 2) @ labels.flatten(2)
    return (probability @ hist).unflatten(-1, (6, 16))


class Prototypes(Cumulative):
    def __init__(self):
        super().__init__()
        self.phenotypes = nn.Sequential(nn.Linear(24, 48), nn.GELU(), nn.Linear(48, 12))
        self.visible = nn.Linear(32, 12, bias=False)
        self.temperature = nn.Parameter(torch.tensor(0.))
        self.influence = nn.Parameter(torch.full((6, 1), -2.))

    def components(self, features, y):
        mid, tie = ranks(y)
        log = y.log1p()
        z = (log-log.mean(1, keepdim=True))/log.std(1, keepdim=True).clamp_min(.15)
        measured = torch.cat((log/4, z, 2*mid-1, tie), -1)
        return self.phenotypes(measured).softmax(-1), self.visible(features).tanh()

    def correct(self, logits, coords, membership, labels, mode, check=False):
        if mode == 'disabled':
            return logits, 0.
        if mode == 'rotated':
            membership = membership.roll(1, dims=1)
        n = labels.size(1)
        mean, var = summaries(coords[:, :n], membership, mode)
        prob = posterior(coords[:, n:], membership, mean, var, self.temperature.sigmoid())
        p = profiles(prob, membership, labels)
        error = 0.
        if check:
            # Marginalizing over measured rows first must yield identical bin masses.
            weights = (prob/membership.sum(1)[:, None]) @ membership.transpose(1, 2)
            direct = weights @ labels.flatten(2)
            error = max(float((direct-p.flatten(2)).abs().max()),
                        float((weights.sum(-1)-1).abs().max()), float((p.sum(-1)-1).abs().max()))
        offset = (16*p).clamp_min(1.e-6).log()
        return logits+2*self.influence.sigmoid()*offset, error

    def forward(self, x, y, mode='joint'):
        n = y.shape[1]
        if (n not in (64, 96, 128) or x.shape[1] <= n or x.shape[2:] != (5,)
                or y.shape != (len(x), n, 6) or not torch.isfinite(y).all() or y.min() < 0
                or not torch.isfinite(x).all() or x.min() < 0):
            raise ValueError('Require visible counts and a complete paired panel')
        if n == 64:
            logits, features, labels, _ = _source(self, x, y)
        else:
            a, b, initial, labels = self.initial(x, y)
            shared, local, _ = self.update(a[:, :n], b[:, :n], initial[:, :n], labels, 3)
            change = a[:, n:] @ shared + b[:, n:] @ local
            logits = initial[:, n:]+change.reshape_as(initial[:, n:])
            features = 4*torch.cat((a, b), dim=2)
        membership, coords = self.components(features, y)
        return self.correct(logits, coords, membership, labels, mode)[0]

    @torch.no_grad()
    def checked(self, x, y):
        """Use the independent 64/96 support adapter and replay every ridge solve."""
        logits, features, labels, gap = _source(self, x, y)
        membership, coords = self.components(features, y)
        forecasts = {}
        for mode in ('joint', 'disabled', 'local', 'pooled', 'rotated'):
            values, error = self.correct(logits, coords, membership, labels, mode, check=True)
            gap = max(gap, error)
            if not torch.isfinite(values).all() or gap >= 1.e-9:
                raise ArithmeticError('Unverified prototype forecast')
            forecasts[mode] = values
        return forecasts, gap

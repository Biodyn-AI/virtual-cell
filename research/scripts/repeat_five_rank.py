"""Learn a neural prior and a reference-conditioned predictor of six marker ranks."""
from copy import deepcopy
import numpy as np
import torch
from torch import nn

from scripts.repeat_percentile_learning import ranks, measure


def training(x, y, names, weights):
    """Exclude both receiving programs before fitting even the reference-free prior."""
    site = np.array(['NewYork' if k.startswith(tuple(f'P{i}_' for i in range(1, 7)))
                     else k.split('-')[0] for k in names])
    keep = ~np.isin(site, ('MGB', 'NewYork'))
    study, idx = np.unique(site[keep], return_inverse=True)
    mass = weights[keep].astype(float)
    mass /= np.bincount(idx, weights=mass)[idx]*len(study)
    return x[keep][:, :, [0, 1, 2, 4, 5]], y[keep], mass


def center(x, dim):
    return x-x.mean(dim=dim, keepdim=True)


def update(features, residual, penalty):
    """Solve each participant and marker's ridge regression with a free intercept."""
    n = residual.shape[1]
    reference = center(features[:, :, :n], 2)
    query = center(features[:, :, n:], 2)
    transpose = reference.transpose(-1, -2)
    eye = torch.eye(features.shape[-1], dtype=features.dtype, device=features.device)
    product = transpose @ residual.transpose(1, 2).unsqueeze(-1)
    coefs = torch.linalg.solve(transpose @ reference + penalty*eye, product)
    return (query @ coefs).squeeze(-1).transpose(1, 2)


class RankNet(nn.Module):
    """A rank prior and marker-specific features for the reference residuals."""

    def __init__(self, conditional=True):
        super().__init__()
        self.start = nn.Linear(45, 96)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 128), nn.GELU(), nn.Linear(128, 96))
            for _ in range(3))
        self.pool = nn.Linear(192, 96)
        self.norm = nn.LayerNorm(96)
        self.end = nn.Linear(96, 6)
        self.map = nn.Linear(96, 6*24) if conditional else None

    def forward(self, x, paired, *, penalty=1., permutation=None):
        n = paired.shape[1]
        if (x.ndim != 3 or x.size(-1) != 5 or paired.shape != (len(x), n, 6)
                or n < 2 or x.size(1) < n+2 or penalty <= 0):
            raise ValueError('Require paired reference cells and complete five-input queries')
        mid, tie = ranks(x)
        log = x.log1p()
        mean = log.mean(1, keepdim=True)
        sd = log.std(1, keepdim=True).clamp_min(.15)
        shifted = log-mean
        fraction = (x > 0).to(x.dtype).mean(1, keepdim=True)
        h = self.start(torch.cat((log/4, shifted, shifted/sd, center(shifted, 2), mid*2-1, tie,
                                  mean.expand_as(x)/4, sd.expand_as(x), fraction.expand_as(x)), 2))
        h = h+self.blocks[0](h)
        h = h+self.pool(torch.cat((h.mean(1, keepdim=True), h.std(1, keepdim=True)), 2))
        for block in self.blocks[1:]:
            h = h+block(h)
        h = self.norm(h)
        prior = self.end(h).sigmoid()
        start = center(prior[:, n:], 1)+.5
        if self.map is None:
            return start, start
        residual = ranks(paired)[0]-center(prior[:, :n], 1)-.5
        if permutation is not None:
            residual = residual[:, permutation]
        features = self.map(h).tanh().reshape(*x.shape[:2], 6, 24).transpose(1, 2)
        return start+update(features, residual, penalty), start


def train(x, y, mass, seed, *, steps=3600, batch=8, averaging=900, period=30, progress=None):
    """Fit on matched batches with identical starting weights for all shared layers."""
    torch.manual_seed(seed)
    visible, hidden, weights = (torch.as_tensor(v, dtype=torch.float32) for v in (x, y, mass))
    net = RankNet()
    direct = deepcopy(net)
    direct.map = None
    branches = {}
    for key, model in [('conditioned', net), ('direct', direct)]:
        opt = torch.optim.AdamW(model.parameters(), lr=.0006)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00002)
        branches[key] = model, opt, schedule, torch.optim.swa_utils.AveragedModel(model)
    if not 0 < period <= averaging <= steps:
        raise ValueError('Invalid averaging schedule')
    for step in range(steps):
        ids = torch.multinomial(weights, batch, replacement=True)[:, None]
        order = torch.rand(batch, 256).argsort(1)
        # Reuse the earlier measurement simulator. Its placeholder channel is never a feature.
        padded = nn.functional.pad(visible[ids, order], (0, 1))
        observed, outcome = measure(padded, hidden[ids, order], step)
        target = ranks(outcome[:, 128:])[0]
        for model, opt, schedule, average in branches.values():
            prediction, prior = model(observed[:, :, :5], outcome[:, :128])
            loss = (prediction-target).square().mean()
            if model.map is not None:
                loss = loss+.25*(prior-target).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step >= steps-averaging and (steps-step-1) % period == 0:
                average.update_parameters(model)
        if progress is not None and (step+1) % 300 == 0:
            progress(step+1)
    return {k:v[-1].module.state_dict() for k,v in branches.items()}

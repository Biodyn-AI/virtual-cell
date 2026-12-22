"""Learn a correction to six within-person ranks from sixteen paired cells."""
from copy import deepcopy
import time

import numpy as np
import torch
from torch import nn

from scripts.repeat_percentile_diversity import Blocks
from scripts.repeat_percentile_learning import measure, ranks
from scripts.repeat_percentile_range import shift


def count_ranks(cdf):
    """Compare one draw per cell with an independent draw from a uniform peer."""
    cdf = np.asarray(cdf, dtype=float)
    if (cdf.ndim != 3 or cdf.shape[1:] != (6, 64) or len(cdf) < 2
            or not (cdf.min() >= 0 and cdf.max() <= 1) or np.diff(cdf).min() < -1.e-5):
        raise ValueError('Require six ordered 64-cutpoint distributions per query')
    # A monotone envelope only corrects possible floating point inversions.
    cumulative = np.maximum.accumulate(cdf, axis=-1)
    mass = np.diff(cumulative, axis=-1, prepend=0., append=1.)
    peer = mass.mean(0)
    return (mass * (peer.cumsum(-1) - .5*peer)).sum(-1)


def references(x, y):
    if (x.ndim != 3 or x.size(1) < 18 or x.size(2) != 6 or y.shape != (len(x), 16, 6)):
        raise ValueError('Expect sixteen pairs followed by at least two queries')
    return dict(blind=x[:, :16], rotated=y.roll(1, 1), paired=y)


@torch.no_grad()
def features(base, x):
    """The direct predictor sees visible counts only, including the references."""
    p = base(x)[0]
    log = x.log1p()
    centered = log - log.mean(1, keepdim=True)
    mid, tie = ranks(x)
    scaled = centered/log.std(1, keepdim=True).clamp_min(.15)
    return p, torch.cat([log/4, centered, scaled, 2*mid-1, tie, 4*p-2], -1)


class Correction(nn.Module):
    """Attend to paired cells and correct the frozen direct estimate."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(36, 64), nn.GELU(), nn.Linear(64, 48))
        self.keys = nn.Linear(48, 48)
        self.values = nn.Sequential(nn.Linear(78, 64), nn.GELU(), nn.Linear(64, 48))
        self.adjust = nn.Sequential(nn.Linear(144, 64), nn.GELU())
        self.out = nn.Linear(64, 6, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, p, z, y):
        h = self.encode(z)
        paired, query = h[:, :16], h[:, 16:]
        mid, tie = ranks(y)
        log = y.log1p()
        ref = torch.cat([paired, log/4, log-log.mean(1, keepdim=True), 2*mid-1,
                         tie, 4*(mid-p[:, :16])], -1)
        # Keep the distribution of all reference cells alongside the local context.
        def heads(v):
            return v.reshape(len(v), v.size(1), 4, 12).transpose(1, 2)

        values = self.values(ref)
        similarity = heads(query) @ heads(self.keys(paired)).transpose(-2, -1) / 12**.5
        local = (similarity.softmax(-1) @ heads(values)).transpose(1, 2).reshape_as(query)
        summary = values.mean(1, keepdim=True).expand_as(query)
        delta = self.out(self.adjust(torch.cat([query, local, summary], -1)))
        corrected = p[:, 16:] + delta
        return (corrected - corrected.mean(1, keepdim=True) + .5).clamp(0, 1)


def fit(base, x, y, mass, owners, seed, *, steps=4200, batch=8):
    torch.manual_seed(seed)
    blocks = Blocks(owners, len(mass), seed+241)
    cells = [torch.as_tensor(v, dtype=torch.float32) for v in (x, y)]
    weights = torch.as_tensor(mass, dtype=torch.float32)
    initial = Correction()
    branches = {}
    for key in ('blind', 'rotated', 'paired'):
        model = deepcopy(initial)
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        branches[key] = (model, opt, torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, steps, eta_min=.00002), torch.optim.swa_utils.AveragedModel(model))
    start = time.monotonic()
    for step in range(steps):
        selection = blocks.draw(torch.multinomial(weights, batch, replacement=True).numpy())
        order = torch.stack([torch.randperm(256) for _ in selection])
        visible, hidden = (v[selection[:, None], order] for v in cells)
        if step % 3 and (step//3) % 2:
            visible, hidden = shift(visible, hidden, seed*10000 + step)
        else:
            visible, hidden = measure(visible, hidden, step)
        p, z = features(base, visible)
        # Query ranks exclude the references. No query outcome enters the model.
        target = ranks(hidden[:, 16:])[0]
        losses = []
        for key, ref in references(visible, hidden[:, :16]).items():
            model, opt, schedule, avg = branches[key]
            opt.zero_grad(set_to_none=True)
            loss = (model(p, z, ref)-target).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step >= steps*3//4 and ((step+1) % 50 == 0 or step+1 == steps):
                avg.update_parameters(model)
            losses.append(loss.item())
        if not step and len(set(losses)) != 1:
            raise ArithmeticError('Unmatched initial forecasts')
        if not step or (step+1) % 400 == 0 or step+1 == steps:
            print(step+1, np.round(losses, 8), round(time.monotonic()-start, 1), flush=True)
    return {k:v[-1].module.state_dict() for k,v in branches.items()}, blocks.uses

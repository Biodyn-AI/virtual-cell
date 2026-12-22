"""Estimate marker-specific local regressions from 128 paired cells."""
from copy import deepcopy
import time

import numpy as np
import torch
from torch import nn

from scripts.repeat_percentile_diversity import Blocks
from scripts.repeat_percentile_learning import measure, ranks
from scripts.repeat_percentile_range import shift
from scripts.repeat_percentile_sixteen import features


def local(z, residual, weights):
    """Solve a unit-penalty ridge with a free intercept per person and marker."""
    ref = z[:, :, :128]
    # The precision controls both relative influence and overall shrinkage.
    normalized = weights / weights.sum(-1, keepdim=True)
    mean_x = (ref * normalized.unsqueeze(-1)).sum(-2, keepdim=True)
    mean_y = (residual * normalized).sum(-1, keepdim=True)
    design = ref - mean_x
    left = (design * weights.unsqueeze(-1)).transpose(-2, -1)
    gram = left @ design + torch.eye(z.size(-1), dtype=z.dtype, device=z.device)
    coef = torch.linalg.solve(gram, left @ (residual-mean_y).unsqueeze(-1))
    return ((z[:, :, 128:]-mean_x) @ coef).squeeze(-1) + mean_y


class Ridge(nn.Module):
    """Learn which visible features and reference cells inform each hidden rank."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(54, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.output = nn.Linear(64, 6*17, bias=False)
        # Uniform and learned precision start with identical predictions.
        with torch.no_grad():
            self.output.weight.view(6, 17, 64)[:, -1].zero_()

    def forward(self, p, z, y, *, weighted=True):
        if (p.ndim != 3 or p.size(1) < 130 or p.size(2) != 6
                or z.shape != (*p.shape[:2], 36) or y.shape != (len(p), 128, 6)):
            raise ValueError('Require 128 paired cells followed by at least two visible queries')
        mid, tie = ranks(y)
        log = y.log1p()
        context = torch.cat([log.mean(1)/4, log.std(1), tie.mean(1)], -1)
        h = self.encode(torch.cat((z, context[:, None].expand(-1, p.size(1), -1)), -1))
        fields = self.output(h).reshape(len(p), p.size(1), 6, 17).transpose(1, 2)
        residual = (mid-p[:, :128]).transpose(1, 2)
        weights = (2*fields[:, :, :128, -1].tanh()).exp() if weighted else torch.ones_like(residual)
        delta = local(fields[..., :-1], residual, weights)
        corrected = p[:, 128:] + delta.transpose(1, 2)
        return (.5+corrected-corrected.mean(1, keepdim=True)).clamp(0, 1)


def fit(base, x, y, mass, owners, seed, *, steps=4200, batch=8):
    torch.manual_seed(seed)
    blocks = Blocks(owners, len(mass), seed+250)
    cells = [torch.as_tensor(v, dtype=torch.float32) for v in (x, y)]
    weights = torch.as_tensor(mass, dtype=torch.float32)
    initial = Ridge()
    branches = {}
    for key in ('uniform', 'weighted'):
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
        target = ranks(hidden[:, 128:])[0]
        losses = []
        for key, (model, opt, schedule, avg) in branches.items():
            opt.zero_grad(set_to_none=True)
            estimate = model(p, z, hidden[:, :128], weighted=key == 'weighted')
            loss = (estimate-target).square().mean()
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

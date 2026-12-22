"""Adapt a paired count model to six visible channels and within-sample ranks."""
from copy import deepcopy
import time

import numpy as np
import torch

from scripts.repeat_percentile_diversity import Blocks
from scripts.repeat_percentile_learning import measure, ranks, relative
from scripts.repeat_percentile_range import shift
from scripts.repeat_sparse_distill import sparse
from scripts.repeat_surface_network import GRID, grid_cdf


def count_ranks(cdf):
    """Differentiate the deployed midrank estimator through both cell and peer masses."""
    if (cdf.ndim != 4 or not len(cdf) or cdf.size(1) < 2 or cdf.shape[2:] != (6, 64)
            or not (cdf.min() >= 0 and cdf.max() <= 1) or cdf.diff().min() < -1.e-5):
        raise ValueError('Require six ordered 64-cutpoint distributions per query')
    # Match the tiny numerical inversion repair in repeat_percentile_sixteen.
    ordered = cdf.cummax(-1).values
    boundary = ordered[..., :1]
    mass = ordered.diff(prepend=torch.zeros_like(boundary), append=torch.ones_like(boundary))
    return relative(mass)


def prepare(x, y):
    """Restore the inherited CD69 slot, keeping all query outcomes out of the inputs."""
    if x.ndim != 3 or x.shape[1:] != (256, 6) or y.shape != x.shape:
        raise ValueError('Require 256 cells with six visible and six hidden channels')
    padded = torch.cat((x[:, :, :4], torch.zeros_like(x[:, :, :1]), x[:, :, 4:]), -1)
    reference = torch.cat((padded[:, :128], y[:, :128]), -1)
    return reference, padded[:, 128:], y[:, 128:]


def fit(model, x, y, mass, owners, seed, *, steps=1200, batch=2):
    """Compare the two losses with identical starting weights and historical episodes."""
    if (x.shape != y.shape or x.shape != (len(owners), 256, 6) or steps < 1 or batch < 1):
        raise ValueError('Require paired training blocks and a positive training budget')
    torch.manual_seed(seed)
    blocks = Blocks(owners, len(mass), seed+229)
    cells = [torch.as_tensor(v, dtype=torch.float32) for v in (x, y)]
    weights = torch.as_tensor(mass, dtype=torch.float32)
    width = torch.tensor(np.diff(np.log1p(GRID)), dtype=torch.float32)
    branches = {}
    for key in ('rank', 'count'):
        net = deepcopy(model).train()
        opt = torch.optim.AdamW(net.parameters(), lr=.00005)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.000005)
        branches[key] = net, opt, schedule, torch.optim.swa_utils.AveragedModel(net)

    start = time.monotonic()
    for step in range(steps):
        selection = blocks.draw(torch.multinomial(weights, batch, replacement=True).numpy())
        order = torch.stack([torch.randperm(256) for _ in selection])
        visible, hidden = (v[selection[:, None], order] for v in cells)
        # Generate one historical training scene before splitting it into paired and query cells.
        if step % 3 and (step//3) % 2:
            visible, hidden = shift(visible, hidden, seed*10000 + step)
        else:
            visible, hidden = measure(visible, hidden, step)
        reference, query, target = prepare(visible, hidden)
        truth, mid = grid_cdf(target), ranks(target)[0]
        losses = []
        for key, (net, opt, schedule, avg) in branches.items():
            opt.zero_grad(set_to_none=True)
            estimate = sparse(net, reference, query)
            if not step and key == 'rank':
                initial = estimate.detach()
            if not step and key == 'count' and not torch.equal(estimate, initial):
                raise ArithmeticError('Unmatched initial forecasts')
            loss = ((estimate-truth).square()*width).sum(-1).mean()
            if key == 'rank':
                loss = (count_ranks(estimate)-mid).square().mean() + .02*loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step >= steps*3//4 and ((step+1) % 50 == 0 or step+1 == steps):
                avg.update_parameters(net)
            losses.append(loss.item())
        if not step or (step+1) % 100 == 0 or step+1 == steps:
            print(step+1, np.round(losses, 8), round(time.monotonic()-start, 1), flush=True)
    return {key: branch[-1].module.state_dict() for key, branch in branches.items()}

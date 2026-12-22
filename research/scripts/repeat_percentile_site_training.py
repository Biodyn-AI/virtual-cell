"""Update historical antibody networks on a receiving laboratory's paired cells only."""
from copy import deepcopy

import numpy as np
import torch

from scripts.repeat_percentile_align import count_ranks
from scripts.repeat_percentile_learning import ranks
from scripts.repeat_sparse_distill import sparse
from scripts.repeat_surface_network import GRID, grid_cdf


def episode(x, y, batch):
    """Split each sampled participant's 128 reference cells into 64 context and 64 targets."""
    people = torch.randint(len(x), (batch, 1))
    order = torch.stack([torch.randperm(128) for _ in range(batch)])
    a, b = x[people, order], y[people, order]
    visible = torch.cat((a[:, :, :4], torch.zeros_like(a[:, :, :1]), a[:, :, 4:]), -1)
    return torch.cat((visible[:, :64], b[:, :64]), -1), visible[:, 64:], b[:, 64:]


def adapt(parent, x, y, seed, *, steps=128, batch=4):
    """Match both supervised losses on the same limited bank, without query cells."""
    if (len(x) < 2 or x.shape != (len(x), 128, 6) or y.shape != x.shape or steps < 1 or batch < 1
            or any(t.dtype.kind not in 'ui' or t.min() < 0 for t in (x, y))):
        raise ValueError('Require 128 paired six-channel reference rows per participant')
    x, y = [torch.as_tensor(t, dtype=torch.float32) for t in (x, y)]
    torch.manual_seed(seed)
    width = torch.tensor(np.diff(np.log1p(GRID)), dtype=torch.float32)
    branches = {}
    for key in ('rank', 'count'):
        net = deepcopy(parent).train()
        opt = torch.optim.AdamW(net.parameters(), lr=1.e-5)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1.e-6)
        branches[key] = net, opt, schedule, torch.optim.swa_utils.AveragedModel(net)
    for step in range(steps):
        ref, query, target = episode(x, y, batch)
        truth, mid = grid_cdf(target), ranks(target)[0]
        for key, (net, opt, schedule, average) in branches.items():
            opt.zero_grad(set_to_none=True)
            estimate = sparse(net, ref, query)
            loss = ((estimate-truth).square()*width).sum(-1).mean()
            if key == 'rank':
                loss = (count_ranks(estimate)-mid).square().mean() + .02*loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step >= steps//2 and ((step+1) % 8 == 0 or step+1 == steps):
                average.update_parameters(net)
    return {key: branch[-1].module.state_dict() for key, branch in branches.items()}


def combine(joint, rank, count):
    """Average two adapted predictions before combining with the earlier correction."""
    if (joint.ndim != 2 or joint.shape[1] != 6 or not len(joint)
            or any(p.shape != joint.shape or not (p.min() >= 0 and p.max() <= 1)
                   for p in (joint, rank, count))):
        raise ValueError('Require three aligned six-marker forecasts')
    return .5*joint + .25*(rank+count)

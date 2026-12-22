"""Change how many paired cells guide each neural update, keeping the labels fixed."""
from copy import deepcopy
import numpy as np
import torch

from scripts.repeat_percentile_align import count_ranks
from scripts.repeat_percentile_learning import ranks
from scripts.repeat_percentile_site_training import episode
from scripts.repeat_sparse_distill import sparse
from scripts.repeat_surface_network import GRID, grid_cdf


def paired(x, y, batch):
    """Reuse the split into halves and enlarge the context with another disjoint quarter."""
    small, visible, labels = episode(x, y, batch)
    more = torch.cat((visible[:, :32], labels[:, :32]), -1)
    return small, torch.cat([small, more], 1), visible[:, 32:], labels[:, 32:]


def adapt(parent, x, y, seed, *, steps=128, batch=8):
    if (len(x) < 2 or x.shape != (len(x), 128, 6) or y.shape != x.shape or steps < 1 or batch < 1
            or any(t.dtype.kind not in 'ui' or t.min() < 0 for t in (x, y))):
        raise ValueError('Require 128 paired six-channel reference rows per participant')
    x, y = [torch.as_tensor(t, dtype=torch.float32) for t in (x, y)]
    torch.manual_seed(seed)
    width = torch.tensor(np.diff(np.log1p(GRID)), dtype=torch.float32)
    branches = {}
    for key in ('context64', 'context96'):
        net = deepcopy(parent).train()
        opt = torch.optim.AdamW(net.parameters(), lr=1.e-5)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1.e-6)
        branches[key] = net, opt, schedule, torch.optim.swa_utils.AveragedModel(net)
    for step in range(steps):
        small, large, query, target = paired(x, y, batch)
        truth, mid = grid_cdf(target), ranks(target)[0]
        for ref, (net, opt, schedule, average) in zip((small, large), branches.values(), strict=True):
            opt.zero_grad(set_to_none=True)
            estimate = sparse(net, ref, query)
            count_loss = ((estimate-truth).square()*width).sum(-1).mean()
            loss = (count_ranks(estimate)-mid).square().mean() + .02*count_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step >= steps//2 and ((step+1) % 8 == 0 or step+1 == steps):
                average.update_parameters(net)
    return {key: branch[-1].module.state_dict() for key, branch in branches.items()}

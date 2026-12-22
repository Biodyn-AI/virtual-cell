"""Learn the joint probability of two measured categories from a lab's paired cells."""
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from scripts.repeat_percentile_context_size import paired
from scripts.repeat_percentile_state_training import states
from scripts.repeat_surface_network import GRID


def example(x, y):
    """Select the cutoff using only the 96 context cells in each training episode."""
    _, ref, query, target = paired(x, y, 8)
    median = ref[:, :, 7:9].median(1).values
    grid = torch.as_tensor(GRID[:-1], device=x.device)
    index = (median[:, :, None]-grid).abs().argmin(-1)
    return ref, query, index, states(target, index)


def marginal_loss(logits, labels):
    """Sum binary log losses without forcing the network's probabilities to be independent."""
    logp = logits.log_softmax(-1)
    # The low bit is CD4 and the high bit is CD8. Sum over the other bit.
    cells = logp.reshape(-1, 2, 2)
    y = labels.flatten()
    return F.nll_loss(cells.logsumexp(1), y%2) + F.nll_loss(cells.logsumexp(2), y//2)


def adapt(parent, x, y, seed, *, steps=128):
    """Update identical copies with the same splits, changing only the loss."""
    if (len(x) < 2 or x.shape != (len(x), 128, 6) or y.shape != x.shape or steps < 1
            or any(t.dtype.kind not in 'ui' or t.min() < 0 for t in (x, y))):
        raise ValueError('Require 128 paired six-channel reference rows per participant')
    x, y = [torch.as_tensor(t, dtype=torch.float32) for t in (x, y)]
    branches = {}
    for key in ('marginal', 'joint'):
        net = deepcopy(parent).train()
        opt = torch.optim.AdamW(net.parameters(), lr=1.e-5)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1.e-6)
        branches[key] = net, opt, schedule, torch.optim.swa_utils.AveragedModel(net)
    torch.manual_seed(seed)
    for step in range(steps):
        ref, query, index, labels = example(x, y)
        for key, (net, opt, schedule, average) in branches.items():
            opt.zero_grad(set_to_none=True)
            logits = net(ref, query, index, explicit=True)
            if step == 0:
                if key == 'marginal':
                    initial = logits.detach()
                elif not torch.equal(logits, initial):
                    raise ArithmeticError('Initial scores must match')
            if key == 'marginal':
                loss = marginal_loss(logits, labels)
            else:
                loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step >= steps//2 and ((step+1) % 8 == 0 or step+1 == steps):
                average.update_parameters(net)
    return {key: branch[-1].module.state_dict() for key, branch in branches.items()}

"""Learn how reference errors from other participants affect the local neural forecast."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from scripts.repeat_percentile_align import count_ranks
from scripts.repeat_percentile_context_size import paired
from scripts.repeat_percentile_learning import ranks
from scripts.repeat_sparse_distill import sparse
from scripts.repeat_surface_network import GRID, grid_cdf


class RetrievalModel(nn.Module):
    """Add retrieved features at the first linear projection, preserving the initial model."""

    def __init__(self, base):
        super().__init__()
        self.base = deepcopy(base)
        self.extra = nn.Linear(18, 192, bias=False)
        nn.init.zeros_(self.extra.weight)

    def forward(self, ref, query, features):
        if features.shape != (len(ref), ref.size(1)+query.size(1), 18):
            raise ValueError('Require 18 retrieval features per reference and query')
        embedding = self.extra(features*8.)
        handle = self.base.project.register_forward_hook(lambda module, args, output: output+embedding)
        try:
            return sparse(self.base, ref, query)
        finally:
            handle.remove()


def split(x, y, features):
    """Carry both sets of features through the same permutation as the paired cells."""
    _, ref, query, target = paired(x, torch.cat([y, features], -1), 8)
    extra = torch.cat([ref[:, :, 13:], target[:, :, 6:]], 1)
    return ref[:, :, :13], query, target[:, :, :6], extra


def adapt(parent, x, y, features, seed, *, steps=128):
    """Train matched and shuffled retrieval with the study 274 splits and losses."""
    if (len(x) < 2 or x.shape != (len(x), 128, 6) or y.shape != x.shape or steps < 1
            or any(t.dtype.kind not in 'ui' or t.min() < 0 for t in (x, y))
            or features.shape != (len(x), 128, 36) or not np.isfinite(features).all()):
        raise ValueError('Require paired reference cells and both sets of retrieval features')
    x, y, features = [torch.as_tensor(t, dtype=torch.float32) for t in (x, y, features)]
    width = torch.tensor(np.diff(np.log1p(GRID)), dtype=torch.float32)
    branches = {}
    for key in ('shuffled', 'matched'):
        net = RetrievalModel(parent).train()
        opt = torch.optim.AdamW([dict(params=net.base.parameters(), lr=1.e-5),
                                 dict(params=net.extra.parameters(), lr=.001)])
        decay = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: .55+.45*np.cos(np.pi*t/steps))
        branches[key] = net, opt, decay, torch.optim.swa_utils.AveragedModel(net)
    torch.manual_seed(seed)
    for step in range(steps):
        ref, query, target, extra = split(x, y, features)
        truth, mid = grid_cdf(target), ranks(target)[0]
        if step == 0:
            with torch.no_grad():
                initial = sparse(parent, ref, query)
        for values, (net, opt, decay, avg) in zip(extra.chunk(2, -1), branches.values(), strict=True):
            opt.zero_grad(set_to_none=True)
            estimate = net(ref, query, values)
            if step == 0 and not torch.equal(initial, estimate):
                raise ArithmeticError('Initial forecast differs from the original network')
            count_loss = ((estimate-truth).square()*width).sum(-1).mean()
            loss = (count_ranks(estimate)-mid).square().mean() + .02*count_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            decay.step()
            if step >= steps//2 and ((step+1) % 8 == 0 or step+1 == steps):
                avg.update_parameters(net)
    return {key: branch[-1].module.state_dict() for key, branch in branches.items()}

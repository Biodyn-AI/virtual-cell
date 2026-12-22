"""Learn the joint CD4/CD8 count distribution from within-laboratory reference cells."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.repeat_percentile_align import count_ranks
from scripts.repeat_percentile_dpt import NAMES as EARLIER
from scripts.repeat_percentile_learning import ranks
from scripts.repeat_percentile_regret import optimize
from scripts.repeat_percentile_site_training import episode
from scripts.repeat_sparse_distill import padded
from scripts.repeat_surface_network import GRID, grid_cdf


NAMES = EARLIER + ['direct_marginal', 'direct_pair']


class PairModel(nn.Module):
    """Tilt the 16 pair probabilities while preserving the original four other outputs."""

    def __init__(self, parent):
        super().__init__()
        self.base = deepcopy(parent)
        self.pair = nn.Linear(192, 16)
        nn.init.zeros_(self.pair.weight)
        nn.init.zeros_(self.pair.bias)

    def forward(self, ref, query):
        reference, visible = padded(ref, query)
        # Read the inherited mixture parameters from this same forward pass.
        saved = []
        handle = self.base.output[1].register_forward_hook(
            lambda module, inputs, output: saved.append((inputs[0], output)))
        try:
            original = self.base(reference, visible)
        finally:
            handle.remove()
        features, logits = saved[0]
        shape = query.shape[:2]
        weights, offset, raw_width = logits.reshape(*shape, 7, 12)[:, :, :2].chunk(3, -1)
        tilt = self.pair(features).reshape(*shape, 4, 4)
        scores = weights[:, :, 0, :, None] + weights[:, :, 1, None, :] + tilt
        pair = scores.flatten(-2).softmax(-1).reshape_as(scores)
        mixing = torch.stack((pair.sum(-1), pair.sum(-2)), dim=2)

        # The same log-count units, reference statistics and thresholds as CaptureEstimator.
        logged = torch.log1p(reference[:, :, 20:22])
        scale = logged.std(1, keepdim=True).clamp_min(.23).unsqueeze(-1)
        center = logged.mean(1, keepdim=True).unsqueeze(-1)
        location = center + offset*scale
        width = .035 + F.softplus(raw_width)*scale
        components = ((self.base.threshold-location[..., None])/width[..., None]).sigmoid()
        cdf = (mixing[..., None]*components).sum(-2).clamp(0, 1)
        return torch.cat((cdf, original[:, :, 2:6]), dim=2), pair, components


def observed_probability(weights, components, target, *, joint):
    """Read two count-bin probabilities, including the last open-ended bin."""
    bins = grid_cdf(target[:, :, :2]).logical_not().sum(-1)
    masses = F.pad(components, (0, 1), value=1.).diff(prepend=torch.zeros_like(components[..., :1]))
    index = bins[..., None, None].expand(*bins.shape, weights.size(-1), 1)
    first, second = masses.gather(-1, index).squeeze(-1).unbind(dim=2)
    if joint:
        return (weights*first[..., :, None]*second[..., None, :]).sum((-2, -1))
    return (weights.sum(-1)*first).sum(-1)*(weights.sum(-2)*second).sum(-1)


def adapt(parent, x, y, seed, *, steps=128, batch=4):
    """Optimize the original rank update plus either joint or marginal count likelihood."""
    if (len(x) < 2 or x.shape != (len(x), 128, 6) or y.shape != x.shape or steps < 1 or batch < 1
            or any(t.dtype.kind not in 'ui' or t.min() < 0 for t in (x, y))):
        raise ValueError('Require 128 paired six-channel reference examples per participant')
    x, y = [torch.as_tensor(t, dtype=torch.float32) for t in (x, y)]
    width = torch.tensor(np.diff(np.log1p(GRID)), dtype=torch.float32)
    branches = {}
    for key in ('marginal', 'joint'):
        net = PairModel(parent).train()
        opt = torch.optim.AdamW([dict(params=net.base.parameters(), lr=1.e-5),
                                 dict(params=net.pair.parameters(), lr=1.e-3)])
        decay = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: .55+.45*np.cos(np.pi*t/steps))
        branches[key] = net, opt, decay, torch.optim.swa_utils.AveragedModel(net)
    # Start the episode generator after creating the zero-initialized heads.
    torch.manual_seed(seed)
    for step in range(steps):
        ref, query, target = episode(x, y, batch)
        truth, mid = grid_cdf(target), ranks(target)[0]
        for key, (net, opt, decay, average) in branches.items():
            opt.zero_grad(set_to_none=True)
            estimate, weights, components = net(ref, query)
            prob = observed_probability(weights, components, target, joint=key == 'joint')
            loss = (count_ranks(estimate)-mid).square().mean()
            loss = loss + .02*((estimate-truth).square()*width).sum(-1).mean()
            loss = loss - .002*prob.clamp_min(1.e-12).log().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            decay.step()
            if step >= steps//2 and ((step+1) % 8 == 0 or step+1 == steps):
                average.update_parameters(net)
    return {key: branch[-1].module.state_dict() for key, branch in branches.items()}


def fit(history, receiving, labels):
    """Fit each extension separately. Neither may borrow the other's predictions."""
    if receiving not in history or list(labels) != NAMES:
        raise ValueError('Require the ordered predictions and a receiving cohort')
    source = np.stack([v for k, v in history.items() if k != receiving])
    prior = np.full(len(labels), 1./len(labels))
    return {name: optimize(source, prior, keep=np.r_[:70, index], uniform=True)[0]
            for name, index in [('marginal_extension', 70), ('pair_extension', 71)]}

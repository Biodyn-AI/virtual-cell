"""Learn shared and individual reference corrections to within-person midranks."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from scripts.repeat_five_rank import center
from scripts.repeat_percentile_learning import ranks


def solve(shared, local, residual, *, shared_penalty=1., use_shared=True, use_local=True):
    """Eliminate each local coefficient block before solving the shared ridge system."""
    if shared_penalty <= 0:
        raise ValueError('Require a positive shared ridge penalty')
    y = residual.transpose(1, 2).unsqueeze(-1)
    if not use_shared:
        shared = torch.zeros_like(shared)
    if not use_local:
        local = torch.zeros_like(local)
    eye = torch.eye(local.size(-1), dtype=local.dtype, device=local.device)
    transposed = local.transpose(-1, -2)
    # A single solve gives both local-only coefficients and their response to g.
    rhs = torch.cat((y, shared), dim=-1)
    fitted = torch.linalg.solve(transposed @ local + eye, transposed @ rhs)
    partial = (shared.transpose(-1, -2) @ (rhs - local @ fitted)).sum(0)
    common = torch.linalg.solve(partial[:, :, 1:]+shared_penalty*eye, partial[:, :, :1])
    individual = fitted[:, :, :, :1]-fitted[:, :, :, 1:] @ common
    return common.squeeze(-1), individual.squeeze(-1)


def apply(shared, local, common, individual):
    return ((shared @ common[..., None] + local @ individual[..., None])
            .squeeze(-1).transpose(1, 2))


class Shared(nn.Module):
    """Use one new feature map beside the original signed study 365 network."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.shared = deepcopy(base.map)

    def design(self, x, paired):
        # Reproduce the original frozen representation before both output heads.
        base = self.base
        mid, tie = ranks(x)
        log = x.log1p()
        mean = log.mean(1, keepdim=True)
        sd = log.std(1, keepdim=True).clamp_min(.15)
        shifted = log-mean
        fraction = (x > 0).to(x.dtype).mean(1, keepdim=True)
        h = base.start(torch.cat((log/4, shifted, shifted/sd, center(shifted, 2), mid*2-1, tie,
                                  mean.expand_as(x)/4, sd.expand_as(x), fraction.expand_as(x)), 2))
        h = h+base.blocks[0](h)
        h = h+base.pool(torch.cat((h.mean(1, keepdim=True), h.std(1, keepdim=True)), 2))
        for block in base.blocks[1:]:
            h = h+block(h)
        h = base.norm(h)
        prior = base.end(h).sigmoid()
        n = paired.shape[1]
        initial = center(prior[:, n:], 1)+.5
        residual = ranks(paired)[0]-center(prior[:, :n], 1)-.5
        maps = [layer(h).tanh().reshape(*x.shape[:2], 6, 24).transpose(1, 2)
                for layer in (self.shared, base.map)]
        return ([center(z[:, :, :n], 2) for z in maps], residual,
                [center(z[:, :, n:], 2) for z in maps], initial)

    def forward(self, x, paired, *, shared=True, local=True):
        reference, residual, query, initial = self.design(x, paired)
        coefficients = solve(*reference, residual, use_shared=shared, use_local=local)
        return initial + apply(*query, *coefficients), initial


def predict(model, panels, paired, *, shared_penalty=1., use_shared=True,
            use_local=True, permutation=None):
    """Center each person's queries separately, including unequal query counts."""
    blocks = [model.design(x[None], y[None]) for x,y in zip(panels, paired, strict=True)]
    reference, errors, query, initial = zip(*blocks)
    a, b = [torch.cat(items) for items in zip(*reference)]
    errors = torch.cat(errors)
    if permutation is not None:
        errors = errors[torch.arange(len(errors))[:, None], permutation]
    common, individual = solve(a, b, errors, shared_penalty=shared_penalty,
                               use_shared=use_shared, use_local=use_local)
    return [(v+apply(*q, common, w[None]))[0]
            for q,v,w in zip(query, initial, individual, strict=True)]


def episode(sources, weights):
    studies = np.unique(sources)
    site = studies[torch.randint(len(studies), ()).item()]
    idx = np.flatnonzero(sources == site)
    order = torch.multinomial(torch.as_tensor(weights[idx]), 8, replacement=False)
    return torch.as_tensor(idx)[order]


def simulate(x, y, step):
    if step % 3 == 0:
        return x, y
    group = .8*torch.randn(1, 1, 11)-2.4*torch.rand(1)
    channel = group+.25*torch.randn(len(x), 1, 11)
    depth = (.4*torch.randn(*x.shape[:2], 1)).exp().clamp_max(3.) if step % 3 == 2 else 1.
    rate = (channel.exp()*depth).clamp_max(1.)
    ambient = (.9*torch.randn(1, 1, 11)-1.).clamp(-4., 1.).exp()*depth*(step % 3 == 2)
    def draw(values, where):
        return torch.binomial(values, rate[:, :, where].expand_as(values)) + torch.poisson(
            ambient[:, :, where].expand_as(values))
    return draw(x, slice(5)), draw(y, slice(5, None))


def train(model, x, y, sources, weights, seed, *, progress=None, steps=2700):
    torch.manual_seed(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=.00025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00001)
    average = torch.optim.swa_utils.AveragedModel(model)
    visible, hidden = (torch.as_tensor(z, dtype=torch.float32) for z in (x,y))
    for step in range(steps):
        ids = episode(sources, weights)[:, None]
        order = torch.rand(8, 256).argsort(1)
        observed, outcome = simulate(visible[ids, order], hidden[ids, order], step)
        target = ranks(outcome[:, 128:])[0]
        estimate, prior = model(observed, outcome[:, :128])
        loss = (estimate-target).square().mean()+.25*(prior-target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step >= steps-900 and (steps-step-1) % 30 == 0:
            average.update_parameters(model)
        if progress is not None and (step+1) % 300 == 0:
            progress(step+1)
    return average.module.state_dict()

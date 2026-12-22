"""Paired training controls for the information contained in visible count totals."""
from copy import deepcopy

import torch

from scripts import repeat_percentile_learning as prior
from scripts.repeat_percentile_diversity import Blocks
from scripts.repeat_percentile_range import shift


def channels(x):
    """Transform cells after measurement, without moving counts across cells."""
    if x.ndim != 3 or x.size(2) != 6 or not x.is_floating_point():
        raise ValueError('Expected batch of six measured counts in floating point')
    return dict(many_mix=x, sorted=x.sort(2).values,
                total=x.mean(2, keepdim=True).expand_as(x).contiguous())


def train(x, y, mass, owners, seed, *, steps=4200, batch=8):
    torch.manual_seed(seed)
    blocks = Blocks(owners, len(mass), seed+229)
    cells = [torch.as_tensor(z, dtype=torch.float32) for z in (x, y)]
    weights = torch.as_tensor(mass, dtype=torch.float32)
    # Construct every prior initialization in order to reproduce the generator state.
    initial = {arm: prior.Network(arm) for arm in prior.ARMS if arm != 'natural'}
    branches = {}
    for key in ('many_mix', 'sorted', 'total'):
        net = deepcopy(initial['direct'])
        opt = torch.optim.AdamW(net.parameters(), lr=.0006)
        branches[key] = (net, opt, torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, steps, eta_min=.00002), torch.optim.swa_utils.AveragedModel(net))

    for step in range(steps):
        people = torch.multinomial(weights, batch, replacement=True)
        idx = blocks.draw(people.numpy())
        many = tuple(v[idx] for v in cells)
        with torch.random.fork_rng(devices=[]):
            measured = prior.measure(*many, step)
        # As in study 229 only the original block's measurement advances the RNG.
        prior.measure(*(v[people] for v in cells), step)
        if (step // 3) % 2 and step % 3:
            measured = shift(*many, seed*10000 + step)
        features = channels(measured[0])
        target, _ = prior.ranks(measured[1])
        for key, (net, opt, schedule, avg) in branches.items():
            opt.zero_grad(set_to_none=True)
            estimate, _ = net(features[key])
            (estimate-target).square().mean().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step >= steps * 3 // 4 and ((step+1) % 50 == 0 or step+1 == steps):
                avg.update_parameters(net)
        if (step+1) % 600 == 0:
            print(seed, step+1, flush=True)
    return {k: v[-1].module.state_dict() for k, v in branches.items()}, blocks.uses

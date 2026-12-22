"""Learn midpercentiles from visible cell comparisons in historical specimens."""
from copy import deepcopy

import torch

from scripts import repeat_percentile_learning as prior
from scripts.repeat_percentile_diversity import Blocks
from scripts.repeat_percentile_peer import Peer
from scripts.repeat_percentile_range import shift


def train(x, y, mass, owners, seed, *, steps=4200, batch=8):
    torch.manual_seed(seed)
    blocks = Blocks(owners, len(mass), seed+229)
    cells = [torch.as_tensor(z, dtype=torch.float32) for z in (x, y)]
    weights = torch.as_tensor(mass, dtype=torch.float32)
    # Initialize the new head without changing the historical measurement stream.
    with torch.random.fork_rng(devices=[]):
        initial = Peer()
    for arm in prior.ARMS:
        if arm != 'natural':
            prior.Network(arm)
    stream = torch.Generator().manual_seed(seed+236)
    branches = {}
    for key in ('difference', 'peer'):
        net = deepcopy(initial)
        opt = torch.optim.AdamW(net.parameters(), lr=.0006)
        branches[key] = (net, opt, torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, steps, eta_min=.00002), torch.optim.swa_utils.AveragedModel(net))

    for step in range(steps):
        people = torch.multinomial(weights, batch, replacement=True)
        idx = blocks.draw(people.numpy())
        many = tuple(v[idx] for v in cells)
        with torch.random.fork_rng(devices=[]):
            measured = prior.measure(*many, step)
        # Match the original generator state before the next specimen draw.
        prior.measure(*(v[people] for v in cells), step)
        if (step // 3) % 2 and step % 3:
            measured = shift(*many, seed*10000 + step)
        peers = torch.randint(x.shape[1], (batch, 16), generator=stream)
        for key, (net, opt, schedule, avg) in branches.items():
            opt.zero_grad(set_to_none=True)
            loss = net.objective(*measured, peers, interaction=key == 'peer')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step >= steps * 3 // 4 and ((step+1) % 50 == 0 or step+1 == steps):
                avg.update_parameters(net)
        if (step+1) % 300 == 0:
            print(seed, step+1, flush=True)
    return {k: v[-1].module.state_dict() for k, v in branches.items()}, blocks.uses

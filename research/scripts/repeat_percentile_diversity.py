"""More distinct cells at the same participant draws and optimization budget."""
import argparse
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts import repeat_percentile_learning as prior
from scripts.repeat_percentile_range import shift


ADDED = ('short_mix', 'many_direct', 'many_broad', 'many_ordinal', 'many_mix')


class Blocks:
    """Select a uniform block per draw without advancing the participant generator."""

    def __init__(self, owners, people, seed):
        if (owners.ndim != 1 or owners.dtype.kind not in 'ui' or people < 1
                or not np.array_equal(owners[:people], np.arange(people))
                or owners.min() < 0 or owners.max() >= people):
            raise ValueError('The first blocks must enumerate every participant')
        self.size = np.bincount(owners)
        self.start = self.size.cumsum() - self.size
        self.order = owners.argsort(kind='stable')
        self.rng = np.random.default_rng(seed)
        self.uses = np.zeros(len(owners), dtype=np.int64)

    def draw(self, people):
        indices = self.order[self.start[people] + self.rng.integers(self.size[people])]
        np.add.at(self.uses, indices, 1)
        return indices


def train(x, y, mass, owners, seed, *, steps, batch):
    torch.manual_seed(seed)
    if x.shape != y.shape or len(x) != len(owners):
        raise ValueError('Unmatched blocks')
    blocks = Blocks(owners, len(mass), seed+229)
    cells = [torch.as_tensor(z, dtype=torch.float32) for z in (x, y)]
    weights = torch.as_tensor(mass, dtype=torch.float32)
    # Keep every original initialization, including the intervening flat control.
    initial = {arm: prior.Network(arm) for arm in prior.ARMS if arm != 'natural'}
    branches = {}
    for key in ('direct', 'broad_direct', *ADDED):
        net = deepcopy(initial['ordinal' if key == 'many_ordinal' else 'direct'])
        opt = torch.optim.AdamW(net.parameters(), lr=.0006)
        branches[key] = (net, opt, torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, steps, eta_min=.00002), torch.optim.swa_utils.AveragedModel(net))

    start = time.monotonic()
    for step in range(steps):
        people = torch.multinomial(weights, batch, replacement=True)
        draw = blocks.draw(people.numpy())
        short = tuple(v[people] for v in cells)
        many = tuple(v[draw] for v in cells)
        # Reuse the initial random state for both measurements. Only the original
        # measurement is allowed to affect the next draw of participants.
        with torch.random.fork_rng(devices=[]):
            measured = prior.measure(*many, step)
        control = prior.measure(*short, step)
        wide = many if step % 3 == 0 else shift(*many, seed*10000 + step)
        broad = short if step % 3 == 0 else shift(*short, seed*10000 + step)
        wider = (step // 3) % 2
        mixed = wide if wider else measured
        samples = dict(direct=control, broad_direct=broad, short_mix=broad if wider else control,
                       many_direct=measured, many_broad=wide, many_ordinal=mixed, many_mix=mixed)
        losses = []
        for key, (net, opt, schedule, avg) in branches.items():
            features, outcomes = samples[key]
            target, _ = prior.ranks(outcomes)
            opt.zero_grad(set_to_none=True)
            estimate, logits = net(features)
            mse = (estimate-target).square().mean()
            cost = mse
            if logits is not None:
                bins = (target*prior.BINS).long().clamp_max(prior.BINS-1)
                cost = cost + .01*F.cross_entropy(logits.flatten(0, 2), bins.flatten())
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step >= steps * 3 // 4 and ((step+1) % 50 == 0 or step+1 == steps):
                avg.update_parameters(net)
            losses.append(round(float(mse.detach()), 8))
        if step in (0, 19, steps - 1) or (step + 1) % 200 == 0:
            print(step + 1, losses, round(time.monotonic()-start, 1), flush=True)
    return {k: v[-1].module.state_dict() for k, v in branches.items()}, blocks.uses


def verify(path):
    if prior.digest(path) != path.with_suffix('.sha256').read_text().split()[0]:
        raise ValueError('Changed input snapshot')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('original', type=Path)
    cli.add_argument('broad', type=Path)
    cli.add_argument('destination', type=Path)
    cli.add_argument('seed', type=int, choices=prior.SEEDS)
    args = cli.parse_args()
    torch.set_num_threads(1)
    source = args.destination / 'training.npz'
    path = args.destination / f'diverse_{args.seed}.pt'
    if path.exists():
        raise FileExistsError(path)
    verify(source)
    with np.load(source) as packet:
        states, counts = train(packet['x'], packet['y'], packet['mass'], packet['owners'],
                               args.seed, steps=4200, batch=8)
    for arm, control in [('direct', args.original / f'ordinal_{args.seed}.pt'),
                         ('broad_direct', args.broad / f'broad_{args.seed}.pt')]:
        verify(control)
        before = torch.load(control, weights_only=True, map_location='cpu')['direct']
        after = states.pop(arm)
        if set(before) != set(after) or any(not torch.equal(p, before[k]) for k, p in after.items()):
            raise ValueError('Control weights failed to reproduce')
    print('Exact control weights. Blocks drawn', np.count_nonzero(counts), 'of', len(counts), flush=True)
    with path.with_suffix('.npy').open('xb') as f:
        np.save(f, counts)
    with path.open('xb') as f:
        torch.save(states, f)
    path.with_suffix('.sha256').write_text(prior.digest(path) + '  ' + path.name + '\n')

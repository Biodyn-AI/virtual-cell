"""Paired exposure to a wider range of count scales in the no-reference problem."""
import argparse
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts import repeat_percentile_learning as prior


def shift(x, y, seed):
    """Independent random stream. Changing hidden levels cannot change the measured inputs."""
    n, cells, markers = x.shape
    if y.shape != x.shape or markers != 6:
        raise ValueError('Require matching six-channel training blocks')
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        common = -2.8 + 4.6*torch.rand(n, 1, 1)
        depth = (.5*torch.rand(n, 1, 1)*torch.randn(n, cells, 1)).exp().clamp_max(3)
        scale = (common + .8*torch.randn(n, 1, 12)).clamp(-5, 2.5).exp()
        fraction = .4*torch.rand(n, 1, 12).square()
        noise = (.9*torch.randn(n, 1, 12)-1).clamp(-4, 1).exp()

        def sample(values, columns):
            rate = depth*scale[:, :, columns]
            captured = torch.binomial(values, rate.clamp_max(1.))
            extra = (rate-1.).clamp_min(0)*values
            ambient = rate*fraction[:, :, columns]*values.mean(1, keepdim=True)
            return captured + torch.poisson(extra + ambient + noise[:, :, columns]*depth)

        return sample(x, slice(6)), sample(y, slice(6, None))


def train(x, y, mass, seed, *, steps, batch):
    torch.manual_seed(seed)
    cells = [torch.as_tensor(z, dtype=torch.float32) for z in (x, y)]
    weights = torch.as_tensor(mass, dtype=torch.float32)
    branches = {}
    # Replay every initialization in order to reproduce the original sample draws.
    initial = {arm: prior.Network(arm) for arm in prior.ARMS if arm != 'natural'}
    for regime in ('control','broad'):
        for arm in ('direct','ordinal'):
            net = deepcopy(initial[arm])
            opt = torch.optim.AdamW(net.parameters(), lr=.0006)
            branches[regime, arm] = (net, opt, torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, steps, eta_min=.00002), torch.optim.swa_utils.AveragedModel(net))
    start = time.monotonic()
    for step in range(steps):
        idx = torch.multinomial(weights, batch, replacement=True)
        a, b = [v[idx] for v in cells]
        control = prior.measure(a, b, step)
        broad = (a, b) if step % 3 == 0 else shift(a, b, seed*10000 + step)
        losses = []
        for (regime, arm), (net, opt, schedule, avg) in branches.items():
            features, outcomes = control if regime == 'control' else broad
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
    return tuple({arm: branches[key, arm][-1].module.state_dict() for arm in ('direct','ordinal')}
                 for key in ('control','broad'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('destination', type=Path)
    cli.add_argument('seed', type=int, choices=prior.SEEDS)
    args = cli.parse_args()
    torch.set_num_threads(1)
    source = args.source / 'training.npz'
    previous = args.source / f'ordinal_{args.seed}.pt'
    path = args.destination / f'broad_{args.seed}.pt'
    if path.exists():
        raise FileExistsError(path)
    for artifact in (source, previous):
        if prior.digest(artifact) != artifact.with_suffix('.sha256').read_text().split()[0]:
            raise ValueError('Changed input snapshot')
    with np.load(source) as packet:
        reference, fitted = train(packet['x'], packet['y'], packet['weights'], args.seed, steps=4200, batch=8)
    states = torch.load(previous, weights_only=True, map_location='cpu')
    for arm, params in reference.items():
        if set(states[arm]) != set(params) or any(not torch.equal(p, states[arm][k]) for k, p in params.items()):
            raise ValueError('Control weights failed to reproduce')
    print('Exact control weights', flush=True)
    with path.open('xb') as f:
        torch.save(fitted, f)
    path.with_suffix('.sha256').write_text(prior.digest(path) + '  ' + path.name + '\n')

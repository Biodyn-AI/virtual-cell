"""Within-person relative antibody levels from visible cells alone."""
import argparse
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.repeat_panel_holdout import digest


ARMS = ('direct', 'flat', 'ordinal', 'natural')
SEEDS = (226031, 226057)
BINS = 16


def select(panels):
    """Select the same distinct cells for every training method, using only row indices."""
    rng = np.random.default_rng(22601)
    blocks = []
    for cells in panels.values():
        if cells.ndim != 2 or cells.shape[1] != 13 or len(cells) < 256:
            raise ValueError('Require at least 256 cells per historical sample')
        blocks.append(cells[rng.choice(len(cells), 256, replace=False)])
    table = np.stack(blocks)
    if not (table.min() >= 0 and np.isfinite(table).all() and np.equal(table, np.floor(table)).all()):
        raise ValueError('Expected raw counts')
    table = table.astype(np.int64)
    return table[:, :, [0, 1, 2, 3, 5, 6]], table[:, :, 7:]


def ranks(x):
    """Midpoint and mass of every tie block, separately by sample and marker."""
    by_marker = x.transpose(1, 2).contiguous()
    ordered = by_marker.sort(-1).values
    left = torch.searchsorted(ordered, by_marker)
    right = torch.searchsorted(ordered, by_marker, right=True)
    mid = (left + right) / (2*x.size(1))
    tied = (right - left) / x.size(1)
    return mid.transpose(1, 2), tied.transpose(1, 2)


def relative(p):
    """Probability of exceeding a uniformly chosen peer, with half credit at ties."""
    peer = p.mean(1, keepdim=True)
    return (p * (peer.cumsum(-1) - .5*peer)).sum(-1)


class Network(nn.Module):
    """A shared cell encoder with optional feedback from the whole visible sample."""

    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('Unrecognized predictor')
        self.context = arm != 'flat'
        self.ordinal = arm in ('ordinal', 'natural')
        self.start = nn.Linear(54, 96)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 128), nn.GELU(), nn.Linear(128, 96))
            for _ in range(3))
        self.pool = nn.Linear(192, 96) if self.context else None
        self.end = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 6*BINS if self.ordinal else 6))

    def forward(self, x):
        if x.ndim != 3 or x.size(1) < 2 or x.size(2) != 6:
            raise ValueError('Expected a group of visible cells with six channels')
        mid, tie = ranks(x)
        log = x.log1p()
        mean = log.mean(1, keepdim=True)
        sd = log.std(1, keepdim=True).clamp_min(.15)
        shifted = log - mean
        centered = shifted - shifted.mean(2, keepdim=True)
        fraction = (x > 0).float().mean(1, keepdim=True)
        h = self.start(torch.cat((log / 4, shifted, shifted / sd, centered, mid*2-1, tie,
                                  mean.expand_as(x)/4, sd.expand_as(x), fraction.expand_as(x)), 2))
        h = h + self.blocks[0](h)
        if self.context:
            summary = torch.cat((h.mean(1, keepdim=True), h.std(1, keepdim=True)), 2)
            h = h + self.pool(summary)
        for block in self.blocks[1:]:
            h = h + block(h)
        values = self.end(h)
        if self.ordinal:
            logits = values.view(*x.shape, BINS)
            return relative(logits.softmax(-1)), logits
        p = values.sigmoid()
        return (p - p.mean(1, keepdim=True) + .5).clamp(0, 1), None


def measure(x, y, step):
    """Draw the entire measurement regime before any query marker is sampled."""
    if step % 3 == 0:
        return x, y
    n, cells, _ = x.shape
    scale = .8 * torch.randn(n, 1, 12) - 2.4 * torch.rand(n, 1, 1)
    shared = float(step % 3 == 2)
    depth = (.4 * shared * torch.randn(n, cells, 1)).exp().clamp_max(3)
    efficiency = (depth * scale.exp()).clamp_max(1.)
    ambient = (.9 * torch.randn(n, 1, 12) - 1.).clamp(-4, 1).exp() * depth * shared

    def draw(values, where):
        return torch.binomial(values, efficiency[:, :, where]) + torch.poisson(ambient[:, :, where])

    return draw(x, slice(6)), draw(y, slice(6, None))


def train(x, y, mass, seed, *, steps, batch):
    torch.manual_seed(seed)
    visible, hidden = (torch.as_tensor(t, dtype=torch.float32) for t in (x, y))
    weights = torch.as_tensor(mass, dtype=torch.float32)
    branches = {}
    for key in ARMS:
        net = deepcopy(branches['ordinal'][0]) if key == 'natural' else Network(key)
        opt = torch.optim.AdamW(net.parameters(), lr=.0006)
        branches[key] = (net, opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00002),
                         torch.optim.swa_utils.AveragedModel(net))
    start = time.monotonic()
    for step in range(steps):
        idx = torch.multinomial(weights, batch, replacement=True)
        original = visible[idx], hidden[idx]
        measured = measure(*original, step)
        losses = []
        for key, (net, opt, schedule, avg) in branches.items():
            features, outcomes = original if key == 'natural' else measured
            target, _ = ranks(outcomes)
            opt.zero_grad(set_to_none=True)
            estimate, logits = net(features)
            mse = (estimate-target).square().mean()
            cost = mse
            if logits is not None:
                # The auxiliary label preserves the midrank of ties, even for an all-zero column.
                bins = (target*BINS).long().clamp_max(BINS-1)
                cost = cost + .01*F.cross_entropy(logits.flatten(0, 2), bins.flatten())
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step >= steps * 3 // 4 and ((step + 1) % 50 == 0 or step + 1 == steps):
                avg.update_parameters(net)
            losses.append(round(float(mse.detach()), 8))
        if step == 0 and losses[2] != losses[3]:
            raise ValueError('Different starting predictions')
        if step in (0, 19, steps - 1) or (step + 1) % 200 == 0:
            print(step + 1, losses, round(time.monotonic()-start, 1), flush=True)
    return {key: values[-1].module.state_dict() for key, values in branches.items()}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('seed', type=int, choices=SEEDS)
    args = cli.parse_args()
    torch.set_num_threads(1)
    path = args.root / f'ordinal_{args.seed}.pt'
    if path.exists():
        raise FileExistsError(path)
    training = args.root / 'training.npz'
    if digest(training) != (args.root / 'training.sha256').read_text().split()[0]:
        raise ValueError('Different training sample')
    with np.load(training) as packet:
        states = train(packet['x'], packet['y'], packet['weights'], args.seed, steps=4200, batch=8)
    with path.open('xb') as f:
        torch.save(states, f)
    path.with_suffix('.sha256').write_text(digest(path) + '  ' + path.name + '\n')

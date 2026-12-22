"""Learn from other cells in the same specimen using seven visible channels only."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from scripts import repeat_capture_learning as initial
from scripts.repeat_panel_holdout import digest
from scripts.repeat_population_learning import stratified
from scripts.repeat_sparse_learning import SEEN
from scripts.repeat_surface_network import GRID, grid_cdf


def features(logged, local):
    """For each marker use nearby cells in the other six dimensions, or all other cells."""
    n = logged.size(1)
    if logged.ndim != 3 or logged.size(2) != 7 or n < 2:
        raise ValueError('Require at least two cells with exactly seven visible markers')
    scaled = (logged - logged.mean(1, keepdim=True)) / logged.std(1, keepdim=True).clamp_min(.23)
    other = ~torch.eye(n, dtype=torch.bool, device=logged.device)
    k = math.ceil(.05 * (n - 1))
    stats = []
    for j in range(7):
        if local:
            # Excluding the focal column before computing distances avoids cancellation.
            x = torch.cat((scaled[:, :, :j], scaled[:, :, j+1:]), -1)
            distance = torch.cdist(x, x).square().masked_fill(~other, torch.inf)
            radius = distance.kthvalue(k, dim=-1, keepdim=True).values
            use = distance <= radius + 1e-5
        else:
            use = other
        w = use.to(logged.dtype)
        w = w / w.sum(-1, keepdim=True)
        v = logged[:, :, j]
        moments = w @ torch.stack((v, v.square(), (v > 0).to(v.dtype)), -1)
        mean, square, prevalence = moments.unbind(-1)
        sd = (square - mean.square()).clamp_min(0).sqrt()
        residual = ((v - mean) / sd.clamp_min(.23)).clamp(-4, 4)
        stats.append(torch.stack((mean, sd, prevalence, residual), -1))
    return torch.stack(stats, dim=2)


class Neighborhood(nn.Module):
    def __init__(self, base, local):
        super().__init__()
        self.original = base
        self.local = local
        self.extra = nn.Linear(28, 192, bias=False)
        nn.init.zeros_(self.extra.weight)

    def correction(self, cells):
        # Only the visible log counts from the inherited input layout enter here.
        logged = 4 * cells[:, :, SEEN]
        return self.extra(features(logged, self.local).flatten(2))

    def forward(self, cells):
        return self.original(cells) + self.correction(cells)


def augment(parent, *, local):
    net = deepcopy(parent)
    net.base.project = Neighborhood(net.base.project, local)
    return net


def network(local):
    return augment(initial.network(), local=local)


def train(panels, mass, parent, mode, *, steps, batch):
    torch.manual_seed({'stable': 81451, 'spectrum': 91479}[mode])
    counts = torch.tensor(np.concatenate(list(panels.values())), dtype=torch.float32)
    sizes = torch.tensor(list(map(len, panels.values())))
    weights = torch.tensor(mass)
    membership = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
    width = torch.tensor(np.diff(np.log1p(GRID)), dtype=torch.float32)
    branches = {}
    for key in ('global', 'local'):
        net = augment(parent, local=key == 'local').train()
        extra = net.base.project.extra.weight
        inherited = [p for p in net.parameters() if p is not extra]
        optimizer = torch.optim.AdamW([dict(params=inherited, lr=.000045),
                                       dict(params=[extra], lr=.0006)])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.000005)
        branches[key] = net, optimizer, schedule, torch.optim.swa_utils.AveragedModel(net)
    print(mode, len(panels), len(counts), steps, batch, flush=True)
    start = time.monotonic()
    for step in range(steps):
        if step % 64 == 0:
            counts = counts[(membership.float() + .95 * torch.rand(len(counts))).argsort()]
        cells = initial.simulate(stratified(counts, sizes, weights, batch))['stress']
        target = grid_cdf(cells[:, 16:, 7:])
        losses = []
        for net, optimizer, schedule, average in branches.values():
            optimizer.zero_grad(set_to_none=True)
            estimate = net(cells[:, :16], cells[:, 16:, :7])
            loss = ((estimate - target).square() * width).sum(-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step >= steps * 3 // 4 and ((step + 1) % 100 == 0 or step + 1 == steps):
                average.update_parameters(net)
            losses.append(round(float(loss.detach()), 6))
        if (step + 1) % 100 == 0 or step in (0, 19, steps - 1):
            print(step + 1, losses, round(time.monotonic() - start, 1), flush=True)
    return {key: branch[-1].module.state_dict() for key, branch in branches.items()}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history', type=Path)
    cli.add_argument('capture', type=Path)
    cli.add_argument('destination', type=Path)
    cli.add_argument('mode', choices=('stable', 'spectrum'))
    args = cli.parse_args()
    torch.set_num_threads(1)
    source = args.capture / (args.mode + '_capture.pt')
    destination = args.destination / (args.mode + '_neighbor.pt')
    if destination.exists():
        raise FileExistsError(destination)
    receipt = json.loads(Path('results/repeat_capture_recovery.json').read_bytes())['historical']
    manifest = args.capture / 'historical.sha256'
    if (digest(manifest) != receipt['release']
            or digest(source) + '  ' + source.name not in manifest.read_text().splitlines()):
        raise ValueError('Different parent checkpoint')
    model = initial.network()
    model.load_state_dict(torch.load(source, weights_only=True, map_location='cpu')['stress'])
    panels, mass = initial.historical(args.history)
    state = train(panels, mass, model, args.mode, steps=2400, batch=4)
    with destination.open('xb') as f:
        torch.save(state, f)
    checksum = digest(destination) + '  ' + destination.name
    destination.with_suffix('.sha256').write_text(checksum + '\n')
    print(checksum, flush=True)

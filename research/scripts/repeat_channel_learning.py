"""Learn sensitivity to changes in marker associations at fixed count distributions."""
import argparse
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import torch

from scripts.repeat_bridge_learning import ReferenceModel
from scripts.repeat_capture_learning import historical, simulate
from scripts.repeat_panel_holdout import digest
from scripts.repeat_population_learning import stratified
from scripts.repeat_surface_network import GRID, grid_cdf


def reallocate(x, selected):
    """Shuffle each selected column within quartiles of the other six log counts."""
    if (x.ndim != 3 or x.shape[1:] != (128, 7) or selected.shape != (len(x), 1, 7)
            or selected.dtype != torch.bool):
        raise ValueError('Require 128 visible rows and a per-specimen mask')
    logged = x.log1p()
    # Resolve tied depth values by the random order of cells in this training draw.
    depth = torch.stack([logged[:, :, [k for k in range(7) if k != j]].mean(2)
                         for j in range(7)], 2)
    order = depth.argsort(dim=1, stable=True)
    by_depth = x.gather(1, order).reshape(len(x), 4, 32, 7)
    perm = torch.rand(by_depth.shape).argsort(2)
    shuffled = by_depth.gather(2, perm).reshape_as(x)
    return torch.where(selected, torch.empty_like(x).scatter_(1, order, shuffled), x)


def shifted(cells):
    if cells.ndim != 3 or cells.shape[1:] != (256, 13):
        raise ValueError('Require 128 training and 128 prediction cells')
    # The same channels change in the paired and query blocks. Their values
    # never cross blocks, and hidden measurements never influence allocation.
    selected = (torch.rand(len(cells), 1, 1) < .65) & (torch.rand(len(cells), 1, 7) < .22)
    changed = cells.clone()
    for block in (slice(128), slice(128, None)):
        changed[:, block, :7] = reallocate(cells[:, block, :7], selected)
    return changed


def network():
    # The blind version is the earlier contextual predictor without donor indicators.
    return ReferenceModel(False)


def train(panels, mass, parent, mode, *, steps, batch):
    torch.manual_seed({'stable': 81461, 'spectrum': 91489}[mode])
    counts = torch.tensor(np.concatenate(list(panels.values())), dtype=torch.float32)
    sizes = torch.tensor(list(map(len, panels.values())))
    weights = torch.tensor(mass)
    membership = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
    width = torch.tensor(np.diff(np.log1p(GRID)), dtype=torch.float32)
    branches = {}
    for key in ('base', 'shift'):
        net = deepcopy(parent).train()
        optimizer = torch.optim.AdamW(net.parameters(), lr=.000105)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.000007)
        branches[key] = net, optimizer, schedule, torch.optim.swa_utils.AveragedModel(net)
    print(mode, len(panels), len(counts), steps, batch, flush=True)
    start = time.monotonic()
    for step in range(steps):
        if step % 64 == 0:
            counts = counts[(membership.float() + .95 * torch.rand(len(counts))).argsort()]
        original = simulate(stratified(counts, sizes, weights, batch))['stress']
        target = grid_cdf(original[:, 128:, 7:])
        losses = []
        for key, (net, optimizer, schedule, average) in branches.items():
            cells = original if key == 'base' else shifted(original)
            optimizer.zero_grad(set_to_none=True)
            estimate = net(cells[:, :128], cells[:, 128:, :7])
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
    cli.add_argument('destination', type=Path)
    cli.add_argument('mode', choices=('stable', 'spectrum'))
    args = cli.parse_args()
    torch.set_num_threads(1)
    source = args.history / 'weights' / (args.mode + '_pooled.pt')
    destination = args.destination / (args.mode + '_channel.pt')
    if destination.exists():
        raise FileExistsError(destination)
    if source.with_suffix('.sha256').read_text().split() != [digest(source), source.name]:
        raise ValueError('Different parent checkpoint')
    model = network()
    model.base.load_state_dict(torch.load(source, weights_only=True, map_location='cpu')['pooled'])
    panels, mass = historical(args.history)
    state = train(panels, mass, model, args.mode, steps=3200, batch=4)
    with destination.open('xb') as f:
        torch.save(state, f)
    checksum = digest(destination) + '  ' + destination.name
    destination.with_suffix('.sha256').write_text(checksum + '\n')
    print(checksum, flush=True)

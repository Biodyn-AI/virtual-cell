"""Adapt the previous checkpoint on episodes sampled equally from earlier laboratories."""
import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_surface_capture import CaptureEstimator
from scripts.repeat_surface_depth import historical_panels, remeasure
from scripts.repeat_surface_network import GRID, grid_cdf


def groups(panels, excluded):
    if excluded not in ('Oxford', 'Cambridge', 'none'):
        raise ValueError('Invalid historical fold')
    labs = {}
    for key in sorted(panels):
        study = key.partition('-')[0]
        if key.partition('_')[0] in ('P1', 'P2', 'P3', 'P4', 'P5', 'P6'):
            study = 'NewYork'
        if study not in {'NewYork', 'FredHutch', 'Novartis', 'Cambridge', 'Oxford'}:
            raise ValueError('Unrecognized historical panel')
        if study != excluded:
            labs[key] = study
    sizes = Counter(labs.values())
    if len(sizes) != (5 if excluded == 'none' else 4):
        raise ValueError('Incomplete training split')
    return list(labs), [1/(len(sizes)*sizes[site]) for site in labs.values()]


def draw(table, sizes, weights, batch):
    """Sample unique rows within each episode without a fixed reference boundary."""
    indices = torch.multinomial(weights, batch, replacement=True)
    # Select a cyclic slice of the training panel's current shuffled ordering.
    chosen = sizes[indices, None]
    first = torch.rand(batch, 1, device=table.device)
    offset = (first*chosen).long()
    starts = sizes.cumsum(0)-sizes
    rows = (offset+torch.arange(256, device=table.device)) % chosen
    return table[starts[indices, None]+rows]


def thin(counts, background=True):
    """Retain a subset of existing tag molecules, reducing excess depth variation."""
    batch, n, d = counts.shape

    def uniform(rows, columns):
        return torch.rand(batch, rows, columns, device=counts.device)

    # Estimate capture only from the visible panel. Vary the amount removed
    # so both shared depth differences and partial normalization occur.
    logged = counts[:, :, :20].log1p()
    depth = (logged-logged.median(1, keepdim=True).values).median(2, keepdim=True).values
    rate = (.22+.77*uniform(1, 1))*(.5+.7*uniform(1, d))
    probability = (rate*(-.85*uniform(1, 1)*depth).exp()).clamp(max=1.)
    retained = torch.binomial(counts, probability)
    if not background:
        return retained
    # Independent additive counts let an assay lose signal without losing
    # all of its background. No second Poisson draw of the retained signal.
    contaminant = 3.*uniform(1, 1)*uniform(1, d)*(.45*depth).exp()
    return retained + torch.poisson(contaminant)


def perturb(counts, mode):
    """Cover both antibody background changes and shared capture variation."""
    if mode == 'contrast':
        return remeasure(counts)
    if mode == 'thinning':
        keep = torch.rand(len(counts), 1, 1, device=counts.device) < .25
        return torch.where(keep, counts, thin(counts))
    if mode != 'background':
        raise ValueError('Unknown simulation')
    batch, n, d = counts.shape

    def noise(rows, cols):
        return torch.randn(batch, rows, cols, device=counts.device)

    # Approximate each antibody's background by its lower quartile. Move this
    # floor independently of the specific signal while retaining cell covariation.
    floor = counts.kthvalue(64, dim=1, keepdim=True).values
    bg = (floor+.5)*(.62*noise(1, d)+.36*noise(1, 1)).exp()
    excess = (counts-floor).clamp_min(0)
    specific = excess*(.48*noise(1, d)+.21*noise(1, 1)).exp()
    common = (.22*noise(n, 1)).exp()
    local = ((counts+.5)/(floor+.5)).clamp(.05, 1)
    rate = (bg*local + specific)*common
    novel = torch.poisson(rate.clamp(0, 100000))
    return torch.where(torch.rand(batch, 1, 1, device=counts.device) < .42, counts, novel)


def train(folder, mode, excluded, steps):
    seed = {'background': 6823, 'contrast': 1729, 'thinning': 1846}[mode]
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    panels = historical_panels(folder, 'none')
    with np.load(folder/'uk.npz') as data:
        panels.update({key:data[key] for key in data.files})
    names, weights = groups(panels, excluded)
    valid = [panels[key] for key in names]
    if any(len(x) < 256 or x.shape[1] != 27 or x.min() < 0 for x in valid):
        raise ValueError('Invalid panels')
    print(mode, excluded, len(valid), sum(map(len, valid)), 'historical cells', flush=True)
    sizes = torch.tensor([len(x) for x in valid], device='cuda')
    weights = torch.tensor(weights, device='cuda')
    table = torch.tensor(np.concatenate(valid), dtype=torch.float, device='cuda')
    net = CaptureEstimator(head='mixture')
    net.load_state_dict(torch.load(folder/'prior.pt', weights_only=True, map_location='cpu'))
    net.cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0001, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.0001, total_steps=steps, pct_start=.08)
    widths = torch.tensor(np.diff(np.log1p(GRID)), dtype=torch.float, device='cuda')
    # Reorder cells often so a cell has different neighbors across episodes.
    panel = torch.repeat_interleave(torch.arange(len(sizes), device='cuda'), sizes)
    for step in range(steps):
        if step % 40 == 0:
            table = table[torch.argsort(panel.float() + torch.rand(len(panel), device='cuda')*.95)]
        measurements = perturb(draw(table, sizes, weights, 32), mode)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            estimate = net(measurements[:, :128], measurements[:, 128:, :20])
        truth = grid_cdf(measurements[:, 128:, 20:])
        loss = ((estimate-truth).square()*widths).sum(-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        schedule.step()
        if step % 500 == 0:
            print(mode, excluded, step, float(loss.detach()), flush=True)
    if not math.isfinite(loss.item()):
        raise RuntimeError('Invalid final training loss')
    return net.state_dict()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('mode', choices=['background', 'contrast', 'thinning'])
    cli.add_argument('--steps', type=int, default=3600)
    args = cli.parse_args()
    for held in ('Oxford', 'Cambridge', 'none'):
        dest = args.folder/f'{args.mode}_{held}.pt'
        if dest.exists():
            raise FileExistsError(dest)
        torch.save(train(args.folder, args.mode, held, args.steps), dest)

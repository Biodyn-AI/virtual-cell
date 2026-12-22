"""Adapt the original measurement model with full historical blood panels and assay shifts."""
import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_surface_capture import CaptureEstimator
from scripts.repeat_surface_network import GRID, grid_cdf


def historical_panels(folder, excluded):
    """The exclusion is an entire development laboratory, including all its calibration cells."""
    if excluded not in ('FredHutch', 'Novartis', 'none'):
        raise ValueError(excluded)
    panels = {}
    with np.load(folder/'development.npz') as ny:
        for name in sorted(ny.files):
            if name.split('_')[0] in ('P1', 'P2', 'P3', 'P4', 'P5', 'P6'):
                panels[name] = ny[name]
    with np.load(folder/'historical.npz') as old:
        for name in sorted(old.files):
            site = name.split('-')[0]
            if site not in ('FredHutch', 'Novartis'):
                raise ValueError('Unknown historical laboratory')
            if site != excluded:
                panels[name] = old[name]
    for panel in panels.values():
        if panel.shape[1] != 27 or len(panel) < 256 or np.min(panel) < 0:
            raise ValueError('Expected paired historical cells')
    return panels


def episode(table, starts, sizes, batch):
    """Draw disjoint cells in one shuffled, cyclic sample per donor and episode."""
    device = table.device
    donor = torch.randint(len(starts), (batch,), device=device)
    offset = (torch.rand(batch, 1, device=device)*sizes[donor, None]).long()
    rows = (offset + torch.arange(256, device=device)) % sizes[donor, None]
    return table[starts[donor, None] + rows]


def remeasure(counts):
    """Perturb log background and contrast separately while retaining real cell covariance."""
    batch, n, d = counts.shape
    device = counts.device

    def noise(rows, cols):
        return torch.randn(batch, rows, cols, device=device)

    logged = counts.log1p()
    floor = logged.kthvalue(60, dim=1, keepdim=True).values
    shift = .6*noise(1, d) + .5*noise(1, 1)
    contrast = (.98 + .38*noise(1, d)).clamp(.15, 2.)
    scale = torch.where(logged > floor, contrast, 1.)
    adjusted = (floor + shift + (logged-floor)*scale).clamp(.04, 8.5)
    efficiency = (.2*noise(n, 1) + .08*noise(n, d)).exp()
    changed = torch.poisson(adjusted.expm1()*efficiency)
    return torch.where(torch.rand(batch, 1, 1, device=device) < .20, counts, changed)


def train(folder, destination, excluded, steps=2400):
    """Fine-tune a New York pretrained estimator using only earlier studies."""
    torch.manual_seed(7931)
    torch.set_float32_matmul_precision('high')
    panels = historical_panels(folder, excluded)
    rng = np.random.default_rng(7931)
    for array in panels.values():
        rng.shuffle(array)
    print('Excluded', excluded, 'training', list(panels), flush=True)
    table = torch.tensor(np.concatenate(list(panels.values())), device='cuda', dtype=torch.float)
    sizes = torch.tensor([len(v) for v in panels.values()], device='cuda')
    starts = sizes.cumsum(0)-sizes
    model = CaptureEstimator(head='mixture')
    model.load_state_dict(torch.load(folder/'binding3411.pt', weights_only=True, map_location='cpu'))
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00012, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.00012, total_steps=steps,
                                                    pct_start=.08)
    widths = torch.tensor(np.diff(np.log1p(GRID)), device='cuda', dtype=torch.float)
    for step in range(steps):
        panel = remeasure(episode(table, starts, sizes, 24))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            estimate = model(panel[:, :128], panel[:, 128:, :20])
        truth = grid_cdf(panel[:, 128:, 20:])
        loss = ((estimate-truth).square()*widths).sum(-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        schedule.step()
        if step % 400 == 0:
            print(excluded, step, float(loss.detach()), flush=True)
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite training loss')
    torch.save(model.state_dict(), destination)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('exclude', nargs='+', choices=('FredHutch', 'Novartis', 'none'))
    args = cli.parse_args()
    for held in args.exclude:
        target = args.folder/f'depth_{held}.pt'
        if target.exists():
            raise FileExistsError(target)
        train(args.folder, target, held)

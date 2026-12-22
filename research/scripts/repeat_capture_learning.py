"""Train on 11 historical studies with a matched intervention on simulated measurement quality."""
import argparse
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import torch

from scripts import repeat_joint_learning as initial
from scripts.repeat_panel_holdout import digest
from scripts.repeat_pooled_fit import history
from scripts.repeat_population_learning import panel_weights, stratified
from scripts.repeat_sparse_learning import SEEN, PREDICT
from scripts.repeat_surface_network import GRID, grid_cdf


def network():
    return initial.conditioned(initial.anchored(), paired=False)


def combine(prior, additional):
    """Equal study weights. The four added cohorts have exactly 896 cells per person."""
    names, weights = panel_weights(prior)
    studies = {'NewYork' if k.startswith(('P1_', 'P2_', 'P3_', 'P4_', 'P5_', 'P6_'))
               else k.split('-')[0] for k in names}
    sizes = {}
    for key in additional:
        site = key.split('-')[0]
        if site in studies:
            raise ValueError('Historical cohorts overlap')
        sizes[site] = sizes.get(site, 0) + 1
    count = len(studies) + len(sizes)
    panels = {k: prior[k][:, SEEN + PREDICT] for k in names}
    panels.update(additional)
    mass = [v * len(studies) / count for v in weights]
    mass.extend(1 / (count * sizes[k.split('-')[0]]) for k in additional)
    return panels, mass


def historical(folder):
    prior = initial.training_panels(folder / 'training', 7)
    extra = {}
    for site, key, sample, y in history(folder.parent):
        if site not in ('Newcastle', 'MGB', 'Chongqing', 'HCC') or key in extra:
            raise ValueError('Unexpected training sample')
        extra[key] = np.vstack((np.c_[sample['x'], sample['y']], np.c_[sample['query'], y]))
    if (len(prior) != 236 or sum(map(len, prior.values())) != 1151345
            or len(extra) != 201 or any(p.shape != (896, 13) for p in extra.values())):
        raise ValueError('Incomplete training panel')
    return combine(prior, extra)


def simulate(cells):
    """Generate two views with shared identities and independent marker efficiencies."""
    batch, n, _ = cells.shape
    # Draw all specimen and depth factors without looking at any response.
    stress = torch.rand(batch, 1, 1) < .5
    unchanged = torch.rand(batch, 1, 1) < .45
    mild_rate = .45 + .55 * torch.rand(batch, 1, 13)
    # Severe loss is uneven across markers. Some vary mostly with common background.
    depth = (.32 * torch.randn(batch, n, 1)).exp().clamp_max(3)
    efficiency = (.85 * torch.randn(batch, 1, 13)).exp()
    common = (-3.8 + 2.4 * torch.rand(batch, 1, 1)).exp()
    severe_rate = common * efficiency * depth
    severe_rate *= torch.where(torch.rand(batch, 1, 13) < .18, .04, 1.)
    ambient = (.9 * torch.randn(batch, 1, 13) - .45).clamp(-4., 1.5).exp() * depth
    mild, severe = torch.empty_like(cells), torch.empty_like(cells)
    # Sample the query outcomes last so even the pseudorandom numbers used for
    # input simulation cannot depend on the held labels.
    for rows, cols in ((slice(None), slice(7)), (slice(16), slice(7, 13)), (slice(16, None), slice(7, 13))):
        x = cells[:, rows, cols]
        mild[:, rows, cols] = torch.binomial(x, mild_rate[:, :, cols].expand_as(x))
        captured = torch.binomial(x, severe_rate[:, rows, cols].clamp_max(1.))
        severe[:, rows, cols] = captured + torch.poisson(ambient[:, rows, cols])
    mild = torch.where(unchanged, cells, mild)
    return {'mild': mild, 'stress': torch.where(stress, severe, mild)}


def train(panels, mass, parent, mode, *, steps, batch):
    torch.manual_seed({'stable': 81431, 'spectrum': 91459}[mode])
    counts = torch.tensor(np.concatenate(list(panels.values())), dtype=torch.float32)
    sizes = torch.tensor(list(map(len, panels.values())))
    weights = torch.tensor(mass)
    membership = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
    width = torch.tensor(np.diff(np.log1p(GRID)), dtype=torch.float32)
    branches = {}
    for key in ('mild', 'stress'):
        net = deepcopy(parent).train()
        optimizer = torch.optim.AdamW(net.parameters(), lr=.000075)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.000005)
        branches[key] = net, optimizer, schedule, torch.optim.swa_utils.AveragedModel(net)
    print(mode, len(panels), len(counts), steps, batch, flush=True)
    start = time.monotonic()
    for step in range(steps):
        if step % 64 == 0:
            counts = counts[(membership.float() + .95 * torch.rand(len(counts))).argsort()]
        views = simulate(stratified(counts, sizes, weights, batch))
        losses = []
        for key, (net, optimizer, schedule, average) in branches.items():
            cells = views[key]
            optimizer.zero_grad(set_to_none=True)
            estimate = net(cells[:, :16], cells[:, 16:, :7])
            target = grid_cdf(cells[:, 16:, 7:])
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
    cli.add_argument('joint_folder', type=Path)
    cli.add_argument('destination', type=Path)
    cli.add_argument('mode', choices=('stable', 'spectrum'))
    args = cli.parse_args()
    torch.set_num_threads(1)
    source = args.joint_folder / (args.mode + '_joint.pt')
    destination = args.destination / (args.mode + '_capture.pt')
    if destination.exists():
        raise FileExistsError(destination)
    if source.with_suffix('.sha256').read_text().split() != [digest(source), source.name]:
        raise ValueError('Different parent checkpoint')
    model = network()
    model.load_state_dict(torch.load(source, weights_only=True, map_location='cpu')['margins'])
    panels, mass = historical(args.history)
    state = train(panels, mass, model, args.mode, steps=2400, batch=4)
    with destination.open('xb') as f:
        torch.save(state, f)
    checksum = digest(destination) + '  ' + destination.name
    destination.with_suffix('.sha256').write_text(checksum + '\n')
    print(checksum, flush=True)

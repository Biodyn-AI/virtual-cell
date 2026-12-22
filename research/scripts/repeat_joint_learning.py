"""Learn when to trust marker relationships using only the visible specimen."""
import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from scripts.repeat_antigen import training_panels
from scripts.repeat_limited_learning import Limited
from scripts.repeat_population_learning import panel_weights, simulate, stratified
from scripts.repeat_sparse_distill import new_model
from scripts.repeat_sparse_learning import PREDICT, SEEN
from scripts.repeat_surface_network import GRID, grid_cdf


def describe(logged, *, paired):
    """Match marginal inputs across arms. Only paired=True retains co-occurrence."""
    mean = logged.mean(1, keepdim=True)
    shift = logged - mean
    marginal = torch.cat((mean[:, 0] / 4, shift.std(1), (logged == 0).to(logged.dtype).mean(1)), 1)
    if not paired:
        return nn.functional.pad(marginal, (0, 42))
    i, j = torch.triu_indices(7, 7, 1, device=logged.device)

    def correlation(x):
        centered = x - x.mean(1, keepdim=True)
        norm = nn.functional.normalize(centered, dim=1, eps=.01)
        return (norm.transpose(1, 2) @ norm)[:, i, j]

    residual = shift - shift.median(2, keepdim=True).values
    return torch.cat((marginal, correlation(shift), correlation(residual)), 1)


class SpecimenProjection(nn.Module):
    """Modulate the seven per-cell marker effects using the whole visible panel."""

    def __init__(self, original, paired):
        super().__init__()
        self.original = original
        self.paired = paired
        self.adjust = nn.Sequential(nn.Linear(63, 64), nn.SiLU(), nn.Linear(64, 8 * 192, bias=False))
        nn.init.zeros_(self.adjust[-1].weight)

    def correction(self, cells):
        # The inherited feature layout begins with 20 log counts divided by four.
        # All seven indices are visible in both the paired and the query rows.
        logged = 4 * cells[:, :, SEEN]
        summary = describe(logged, paired=self.paired)
        slopes = self.adjust(summary).view(len(cells), 8, 192)
        z = (logged - logged.mean(1, keepdim=True)) / logged.std(1, keepdim=True).clamp_min(.23)
        return nn.functional.pad(z.clamp(-4, 4), (0, 1), value=1.) @ slopes

    def forward(self, cells):
        return self.original(cells) + self.correction(cells)


def conditioned(parent, *, paired):
    net = deepcopy(parent)
    net.base.project = SpecimenProjection(net.base.project, paired)
    return net


def anchored():
    return Limited(new_model(), anchored=True)


def weaken(visible):
    """Randomly replace one input by background. Never touch the response channels."""
    b, n, d = visible.shape
    channel = torch.randint(d, (b, 1, 1))
    replace = (torch.arange(d) == channel) & (torch.rand(b, 1, 1) < .35)
    # A background-only channel may still be associated with general assay depth.
    depth = visible.log1p().mean(2, keepdim=True)
    scale = .6 * (depth - depth.mean(1, keepdim=True))
    rate = (scale + 1.6 * torch.randn(b, 1, 1)).clamp(-4., 4.).exp()
    return torch.where(replace, torch.poisson(rate.expand(b, n, 1)), visible)


def train(panels, parent, mode, *, steps, batch):
    torch.manual_seed({'stable': 73031, 'spectrum': 83047}[mode])
    keys, probabilities = panel_weights(panels)
    counts = torch.tensor(np.concatenate([panels[k] for k in keys]), dtype=torch.float32)
    sizes = torch.tensor([len(panels[k]) for k in keys])
    weights = torch.tensor(probabilities)
    membership = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
    width = torch.tensor(np.diff(np.log1p(GRID)), dtype=torch.float32)
    base = conditioned(parent, paired=False)
    branches = {}
    for key in ('margins', 'joint'):
        # Match initialization, training packets and optimizer between the two arms.
        net = deepcopy(base).train()
        net.base.project.paired = key == 'joint'
        inherited = [p for k, p in net.named_parameters() if not k.startswith('base.project.adjust.')]
        optimizer = torch.optim.AdamW([dict(params=inherited, lr=.00006),
                                       dict(params=net.base.project.adjust.parameters(), lr=.00045)])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.000005)
        branches[key] = net, optimizer, schedule, torch.optim.swa_utils.AveragedModel(net)
    print(mode, len(keys), len(counts), steps, batch, flush=True)
    start = time.monotonic()
    for step in range(steps):
        if step % 64 == 0:
            counts = counts[(membership.float() + .95 * torch.rand(len(counts))).argsort()]
        sample = simulate(stratified(counts, sizes, weights, batch), mode)
        visible = weaken(sample[:, :, SEEN])
        ref = torch.cat((visible[:, :16], sample[:, :16, PREDICT]), 2)
        target = grid_cdf(sample[:, 16:, PREDICT])
        losses = []
        for net, optimizer, schedule, average in branches.values():
            optimizer.zero_grad(set_to_none=True)
            estimate = net(ref, visible[:, 16:])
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
    source = args.history / 'weights' / (args.mode + '_limited.pt')
    destination = args.destination / (args.mode + '_joint.pt')
    if destination.exists():
        raise FileExistsError(destination)
    digest = sha256(source.read_bytes()).hexdigest()
    if source.with_suffix('.sha256').read_text().split() != [digest, source.name]:
        raise ValueError('Different parent checkpoint')
    model = anchored()
    model.load_state_dict(torch.load(source, weights_only=True, map_location='cpu')['anchored'])
    panels = training_panels(args.history / 'training', 7)
    if len(panels) != 236 or sum(map(len, panels.values())) != 1151345:
        raise ValueError('Unexpected historical panel')
    state = train(panels, model, args.mode, steps=2400, batch=4)
    with destination.open('xb') as f:
        torch.save(state, f)
    checksum = sha256(destination.read_bytes()).hexdigest() + '  ' + destination.name
    destination.with_suffix('.sha256').write_text(checksum + '\n')
    print(checksum, flush=True)

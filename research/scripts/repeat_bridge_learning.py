"""Learn which reference rows transfer when two other people provide paired measurements."""
import argparse
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from scripts.repeat_capture_learning import historical, simulate
from scripts.repeat_panel_holdout import digest
from scripts.repeat_pooled_learning import adapted, new_model, sparse
from scripts.repeat_sparse_learning import PREDICT, SEEN
from scripts.repeat_surface_network import GRID, grid_cdf


class Sampler:
    """Draw three different people from one study. No cell appears twice in a draw."""

    def __init__(self, panels):
        groups = {}
        for key, values in panels.items():
            site = ('NewYork' if key.partition('_')[0] in ('P1', 'P2', 'P3', 'P4', 'P5', 'P6')
                    else key.split('-')[0])
            if len(values) < 144 or values.shape[1] != 13:
                raise ValueError('Insufficient cells or differing panel')
            groups.setdefault(site, []).append(torch.as_tensor(values, dtype=torch.float32))
        self.groups = list(groups.values())
        if not groups or min(map(len, self.groups)) < 3:
            raise ValueError('At least three participants per study are needed')

    def draw(self, batch):
        packets = []
        for j in torch.randint(len(self.groups), (batch,)).tolist():
            group = self.groups[j]
            people = torch.randperm(len(group))[:3]
            own, a, b = [group[i][torch.randperm(len(group[i]))[:n]]
                         for i, n in zip(people.tolist(), (144, 56, 56), strict=True)]
            packets.append(torch.cat([own[:16], a, b, own[16:]], 0))
        return torch.stack(packets)


class SourceProjection(nn.Module):
    """Distinguish the recipient and two anonymous reference groups symmetrically."""

    def __init__(self, parent):
        super().__init__()
        self.original = parent
        self.extra = nn.Linear(40, 192, bias=False)
        nn.init.zeros_(self.extra.weight)

    def forward(self, cells):
        # The first 27 channels are scaled log measurements in the inherited layout.
        # Estimate all group statistics using the 128 paired rows alone.
        logged = 4 * cells[:, :, SEEN + PREDICT]
        ref, query = logged[:, :128], logged[:, 128:]
        global_mean = ref.mean(1, keepdim=True)
        signals = []
        for j, rows in enumerate(ref.split((16, 56, 56), dim=1)):
            mean = rows.mean(1, keepdim=True)
            deviation = rows - mean
            if j == 0:
                # The query has no response measurements. Zero is a neutral deviation.
                visible = query[:, :, :7] - mean[:, :, :7]
                deviation = torch.cat([deviation, nn.functional.pad(visible, (0, 6))], 1)
            offset = (mean - global_mean).expand_as(deviation)
            spread = rows.std(1, keepdim=True).expand_as(deviation)
            signals.append(nn.functional.pad(torch.cat([offset, spread, deviation], 2),
                                              (0, 1), value=float(j == 0)))
        owner, first, second = signals
        combined = torch.cat([owner[:, :16], first, second, owner[:, 16:]], 1)
        return self.original(cells) + self.extra(combined)


class ReferenceModel(nn.Module):
    def __init__(self, informed):
        super().__init__()
        self.base = adapted(new_model())
        if informed:
            self.base.project = SourceProjection(self.base.project)

    def forward(self, ref, query):
        if (ref.ndim != 3 or ref.shape[1:] != (128, 13) or query.ndim != 3
                or len(query) != len(ref) or query.shape[-1] != 7 or not query.shape[1]):
            raise ValueError('Expected 16 personal rows, two sets of 56 reference rows and queries')
        return sparse(self.base, ref, query)


def network(informed):
    return ReferenceModel(informed)


def train(panels, parent, mode, *, steps, batch):
    torch.manual_seed({'stable': 81441, 'spectrum': 91469}[mode])
    sampler = Sampler(panels)
    width = torch.tensor(np.diff(np.log1p(GRID)), dtype=torch.float32)
    branches = {}
    for key in ('blind', 'informed'):
        net = deepcopy(parent).train()
        groups = [dict(params=list(net.parameters()))]
        if key == 'informed':
            net.base.project = SourceProjection(net.base.project)
            groups.append(dict(params=net.base.project.extra.parameters(), lr=.0006))
        optimizer = torch.optim.AdamW(groups, lr=.00012)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00001)
        branches[key] = net, optimizer, schedule, torch.optim.swa_utils.AveragedModel(net)
    print(mode, len(sampler.groups), len(panels), steps, batch, flush=True)
    start = time.monotonic()
    for step in range(steps):
        cells = simulate(sampler.draw(batch))['stress']
        target = grid_cdf(cells[:, 128:, 7:])
        losses = []
        for net, optimizer, schedule, average in branches.values():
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
    destination = args.destination / (args.mode + '_bridge.pt')
    if destination.exists():
        raise FileExistsError(destination)
    if source.with_suffix('.sha256').read_text().split() != [digest(source), source.name]:
        raise ValueError('Different parent checkpoint')
    model = network(False)
    model.base.load_state_dict(torch.load(source, weights_only=True, map_location='cpu')['pooled'])
    panels, _ = historical(args.history)
    state = train(panels, model, args.mode, steps=2800, batch=4)
    with destination.open('xb') as f:
        torch.save(state, f)
    checksum = digest(destination) + '  ' + destination.name
    destination.with_suffix('.sha256').write_text(checksum + '\n')
    print(checksum, flush=True)

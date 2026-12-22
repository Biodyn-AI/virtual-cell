"""Learn a joint law for six surface-count indicators from a person's paired cells."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts import repeat_channel_learning as channel
from scripts.repeat_capture_learning import historical, simulate
from scripts.repeat_mentor_learning import checkpoint
from scripts.repeat_panel_holdout import digest
from scripts.repeat_pattern_target import BITS, GRID
from scripts.repeat_population_learning import stratified
from scripts.repeat_surface_network import ReferenceBlock


ARMS = ('direct_pattern', 'factorized', 'pattern')
MODES = ('stable', 'spectrum')


def packet(counts):
    if counts.ndim != 3 or counts.shape[1:] != (256, 13):
        raise ValueError('Require disjoint 128-row training and prediction blocks')
    ref = counts[:, :128]
    median = ref[:, :, 7:].kthvalue(64, dim=1).values
    grid = torch.as_tensor(GRID[:-1])
    cut = grid[(median[..., None] - grid).abs().argmin(-1)]
    code = (counts[:, 128:, 7:] > cut[:, None]).long() @ (1 << torch.arange(6))
    return ref, counts[:, 128:, :7], cut, code


@torch.no_grad()
def marginal(teachers, ref, query, cut):
    index = torch.searchsorted(torch.as_tensor(GRID[:-1]), cut).long()
    column = index[:, None, :, None].expand(-1, query.size(1), -1, -1)
    below = torch.stack([t(ref, query).gather(-1, column).squeeze(-1) for t in teachers])
    return (1 - below.mean(0)).clamp(0, 1)


class Pattern(nn.Module):
    """Shared paired-cell encoder, with direct, independent and associated readouts."""

    def __init__(self):
        super().__init__()
        self.register_buffer('bits', torch.tensor(BITS, dtype=torch.float32))
        self.register_buffer('pairs', torch.triu_indices(6, 6, 1))
        self.project = nn.Linear(76, 96)
        self.layers = nn.ModuleList(ReferenceBlock(96) for _ in range(3))
        self.norm = nn.LayerNorm(96)
        self.direct = nn.Linear(96, 64)
        self.adjust = nn.Linear(96, 6 + 15 + 64)
        nn.init.zeros_(self.adjust.weight)
        nn.init.zeros_(self.adjust.bias)

    def forward(self, ref, query, cut, p):
        if (ref.shape != (len(ref), 128, 13) or query.shape != (len(ref), query.size(1), 7)
                or cut.shape != (len(ref), 6) or p.shape != (*query.shape[:2], 6)):
            raise ValueError('Incompatible joint forecast inputs')
        left, right = self.pairs
        seen = torch.cat((ref[:, :, :7], query), 1).log1p()
        shift = seen - seen.mean(1, keepdim=True)
        visible = torch.cat((seen / 4, shift / seen.std(1, keepdim=True).clamp_min(.23),
                             shift - shift.median(-1, keepdim=True).values), -1)
        y = ref[:, :, 7:]
        logged = y.log1p()
        z = (logged - logged.mean(1, keepdim=True)) / logged.std(1, keepdim=True).clamp_min(.23)
        binary = (y > cut[:, None]).float()
        rate = binary.mean(1, keepdim=True)
        centered = 2 * (binary - rate)
        association = centered[:, :, left] * centered[:, :, right]
        summary = torch.cat((rate, association.mean(1, keepdim=True)), 2)
        # Query rows get probabilities from the count model and no measured targets.
        paired = torch.cat((logged / 4, z, binary, association), 2)
        future = F.pad(p, (12, 15))
        side = torch.cat((F.pad(paired, (0, 1), value=1), F.pad(future, (0, 1))), 1)
        cells = self.project(torch.cat((visible, side, summary.expand(-1, seen.size(1), -1)), 2))
        for layer in self.layers:
            cells = layer(cells, 128)
        h = self.norm(cells[:, 128:])
        intercept, pair, pattern = self.adjust(h).split((6, 15, 64), -1)
        # Center pair effects around the predicted probabilities, then normalize
        # over all 64 patterns. Each pair can vary from one query cell to the next.
        logit = torch.logit(p, eps=.001) + intercept
        independent = logit @ self.bits.T
        pair_basis = self.bits[:, left] * self.bits[:, right]
        correction = (pair @ pair_basis.T - (pair * p[:, :, left]) @ self.bits[:, right].T
                      - (pair * p[:, :, right]) @ self.bits[:, left].T)
        return dict(direct_pattern=self.direct(h), factorized=independent,
                    pattern=independent + correction + .25 * pattern)


def teachers(folder):
    models = []
    for mode in MODES:
        states, _ = checkpoint(folder / (mode + '_channel.pt'))
        for arm in ('base', 'shift'):
            model = channel.network()
            model.load_state_dict(states[arm])
            models.append(model.eval())
    return models


def train(panels, mass, frozen, mode, *, steps, batch):
    torch.manual_seed({'stable': 82229, 'spectrum': 92233}[mode])
    counts = torch.tensor(np.concatenate(list(panels.values())), dtype=torch.float32)
    sizes = torch.tensor(list(map(len, panels.values())))
    weights = torch.tensor(mass)
    membership = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
    net = Pattern().train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.00065)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.000025)
    average = torch.optim.swa_utils.AveragedModel(net)
    print(mode, len(panels), len(counts), steps, batch, flush=True)
    start = time.monotonic()
    for step in range(steps):
        if step % 64 == 0:
            counts = counts[(membership.float() + .95 * torch.rand(len(counts))).argsort()]
        cells = simulate(stratified(counts, sizes, weights, batch))['stress']
        ref, query, cut, code = packet(channel.shifted(cells))
        p = marginal([frozen[step % len(frozen)]], ref, query, cut)
        optimizer.zero_grad(set_to_none=True)
        heads = net(ref, query, cut, p)
        losses = []
        truth = F.one_hot(code, 64).float()
        for logits in heads.values():
            # The log term gives rare patterns a gradient even at near-zero mass.
            brier = (logits.softmax(-1) - truth).square().sum(-1).mean()
            ce = F.cross_entropy(logits.flatten(0, 1), code.flatten())
            losses.append(brier + .25 * ce)
        sum(losses).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step >= steps * 3 // 4 and ((step + 1) % 100 == 0 or step + 1 == steps):
            average.update_parameters(net)
        if (step + 1) % 100 == 0 or step in (0, 19, steps - 1):
            print(step + 1, [round(v.item(), 6) for v in losses], round(time.monotonic() - start, 1), flush=True)
    return average.module.state_dict()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history', type=Path)
    cli.add_argument('channel', type=Path)
    cli.add_argument('destination', type=Path)
    cli.add_argument('mode', choices=MODES)
    args = cli.parse_args()
    torch.set_num_threads(1)
    path = args.destination / (args.mode + '_pattern.pt')
    if path.exists():
        raise FileExistsError(path)
    panels, mass = historical(args.history)
    state = train(panels, mass, teachers(args.channel), args.mode, steps=7200, batch=6)
    with path.open('xb') as f:
        torch.save(state, f)
    path.with_suffix('.sha256').write_text(digest(path) + '  ' + path.name + '\n')

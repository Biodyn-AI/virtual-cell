"""Paired fine-tuning with and without empirical ranks across the sample."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts import repeat_six_learning as six
from scripts.repeat_pattern_learning import MODES, Pattern, historical, marginal, packet, stratified, teachers
from scripts.repeat_panel_holdout import digest
from scripts.repeat_mentor_learning import checkpoint
from scripts.repeat_six_rank import adapted


ARMS = ('repeat', 'rank')


def example(cells, step):
    """Cycle through observed, independently thinned and depth-correlated measurements."""
    if step % 3 == 1:
        ref, query, cut, targets = six.example(cells)
        return ref, query, cut, targets['integrated']
    measured = cells.clone()
    measured[:, :, 4] = 0
    if step % 3 == 2:
        # A common efficiency and background per cell can induce association.
        # Generate visible and reference observations before sampling query labels.
        n = len(cells)
        depth = (.4 * torch.randn(n, 256, 1)).exp().clamp_max(3)
        scale = -2.7 * torch.rand(n, 1, 1) + .75 * torch.randn(n, 1, 13)
        rate = (depth * scale.exp()).clamp_max(1.)
        background = depth * (.85*torch.randn(n, 1, 13) - .8).clamp(-4., 1.).exp()
        background[:, :, 4] = 0
        for rows, cols in ((slice(None), slice(7)), (slice(128), slice(7, 13)),
                           (slice(128, None), slice(7, 13))):
            index = (slice(None), rows, cols)
            sampled = torch.binomial(measured[index], rate[index])
            measured[index] = sampled + torch.poisson(background[index])
    ref, query, cut, codes = packet(measured)
    return ref, query, cut, F.one_hot(codes, 64).float()


def train(panels, mass, initial, frozen, mode, *, steps, batch):
    if not panels or not frozen or steps < 1 or batch < 1 or len(panels) != len(mass):
        raise ValueError('Require historical panels, teachers and positive training schedule')
    torch.manual_seed({'stable': 84121, 'spectrum': 94169}[mode])
    counts = torch.tensor(np.concatenate(list(panels.values())), dtype=torch.float32)
    sizes = torch.tensor(list(map(len, panels.values())))
    weights = torch.tensor(mass)
    membership = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
    arms = {}
    for key in ARMS:
        net = adapted(initial, key == 'rank').train()
        opt = torch.optim.AdamW(net.parameters(), lr=.00016)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00001)
        arms[key] = net, opt, schedule, torch.optim.swa_utils.AveragedModel(net)
    print(mode, len(panels), len(counts), steps, batch, flush=True)
    start = time.monotonic()
    for step in range(steps):
        if step % 64 == 0:
            counts = counts[(membership.float() + .95*torch.rand(len(counts))).argsort()]
        ref, query, cut, target = example(stratified(counts, sizes, weights, batch), step)
        p = marginal([frozen[step % len(frozen)]], ref, query, cut)
        costs = []
        for net, opt, schedule, avg in arms.values():
            opt.zero_grad(set_to_none=True)
            heads = net(ref, query, cut, p)
            cost = sum(six.loss(logits, target) for logits in heads.values())
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step >= steps * 3 // 4 and ((step + 1) % 50 == 0 or step + 1 == steps):
                avg.update_parameters(net)
            costs.append(float(cost.detach()))
        if step == 0 and costs[0] != costs[1]:
            raise ValueError('Different starting predictions')
        if step in (0, 19, steps - 1) or (step + 1) % 100 == 0:
            print(step + 1, costs, round(time.monotonic()-start, 1), flush=True)
    return {key: values[-1].module.state_dict() for key, values in arms.items()}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('history', 'parent', 'previous', 'output'):
        cli.add_argument(name, type=Path)
    cli.add_argument('mode', choices=MODES)
    args = cli.parse_args()
    torch.set_num_threads(1)
    path = args.output / (args.mode + '_rank.pt')
    if path.exists():
        raise FileExistsError(path)
    panels, mass = historical(args.history)
    initial = Pattern()
    states, _ = checkpoint(args.previous / (args.mode + '_six.pt'))
    initial.load_state_dict(states['integrated'])
    fitted = train(panels, mass, initial, teachers(args.parent), args.mode, steps=4800, batch=6)
    with path.open('xb') as f:
        torch.save(fitted, f)
    path.with_suffix('.sha256').write_text(digest(path) + '  ' + path.name + '\n')

"""Adapt the joint readouts to six visible channels with matched count-thinning controls."""
import argparse
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
from scipy.special import betainc
import torch
from torch.nn import functional as F

from scripts import repeat_pattern_learning as pattern
from scripts.repeat_pattern_predict import load


def conditional(counts, rate, cut):
    """Integrate over independent retention draws, conditional on one original cell."""
    if (counts.ndim != 3 or counts.shape[2] != 6 or rate.shape != (len(counts), 1, 6)
            or cut.shape != (len(counts), 6) or not torch.isfinite(counts).all()
            or (counts < 0).any() or not torch.equal(counts, counts.floor())
            or not torch.isfinite(cut).all() or (cut < 0).any()
            or not (rate.min() >= 0 and rate.max() <= 1)):
        raise ValueError('Expected six finite integer counts and valid retention probabilities and cutoffs')
    # Pr[Binomial(n, r) > k] = I_r(k+1, n-k) for n > k, zero otherwise.
    n, k = counts.numpy().astype(float), np.floor(cut.numpy().astype(float))[:, None]
    tail = betainc(k + 1, np.maximum(n - k, 1), rate.numpy().astype(float))
    p = torch.from_numpy(np.where(n > k, tail, 0.)).float()
    # Append probabilities for the new high bit after all existing low-bit patterns.
    law = torch.ones((*p.shape[:2], 1))
    for bit in p.split(1, dim=-1):
        law = torch.cat((law * (1.-bit), law * bit), dim=-1)
    return law


def example(cells):
    """Mask CD69 for both arms. Finish simulating all inputs before query targets."""
    if cells.ndim != 3 or cells.shape[1:] != (256, 13):
        raise ValueError('Expected the original seven visible and six paired channels')
    visible = cells[:, :, :7].clone()
    visible[:, :, 4] = 0
    batch = len(cells)
    # Share a specimen's retention regime across both blocks, varying it by marker.
    floor = torch.rand(batch, 1, 1)
    rates = torch.exp(-((.25 + 2.75 * floor) * torch.rand(batch, 1, 13)))
    rates = torch.where(floor < .2, 1., rates)
    observed = torch.binomial(visible, rates[:, :, :7].expand_as(visible))
    original = cells[:, :, 7:]
    rate = rates[:, :, 7:]
    labels = torch.binomial(original[:, :128], rate.expand(-1, 128, -1))
    joint = torch.cat((observed, F.pad(labels, (0, 0, 0, 128))), dim=2)
    ref, query, cut, _ = pattern.packet(joint)
    integrated = conditional(original[:, 128:], rate, cut)
    actual = torch.binomial(original[:, 128:], rate.expand(-1, 128, -1))
    codes = (actual > cut[:, None]).long() @ (1 << torch.arange(6))
    return ref, query, cut, dict(sampled=F.one_hot(codes, 64).float(), integrated=integrated)


def loss(logits, target):
    """Expected Brier plus one-quarter cross-entropy, including the Brier constant."""
    logp = logits.log_softmax(-1)
    p = logp.exp()
    return (1 + (p.square() - target * (2*p + .25*logp)).sum(-1)).mean()


def train(panels, mass, frozen, mode, *, steps, batch):
    base, teachers = frozen
    torch.manual_seed({'stable': 83103, 'spectrum': 93113}[mode])
    counts = torch.tensor(np.concatenate(list(panels.values())), dtype=torch.float32)
    sizes = torch.tensor(list(map(len, panels.values())))
    weights = torch.tensor(mass)
    membership = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
    arms = {}
    for key in ('sampled', 'integrated'):
        net = deepcopy(base[pattern.MODES.index(mode)]).train()
        optimizer = torch.optim.AdamW(net.parameters(), lr=.00014)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00001)
        arms[key] = net, optimizer, schedule, torch.optim.swa_utils.AveragedModel(net)
    print(mode, len(panels), len(counts), steps, batch, flush=True)
    start = time.monotonic()
    for step in range(steps):
        if step % 64 == 0:
            counts = counts[(membership.float() + .95 * torch.rand(len(counts))).argsort()]
        ref, query, cut, targets = example(pattern.stratified(counts, sizes, weights, batch))
        p = pattern.marginal([teachers[step % len(teachers)]], ref, query, cut)
        costs = []
        for key, (net, optimizer, schedule, average) in arms.items():
            optimizer.zero_grad(set_to_none=True)
            heads = net(ref, query, cut, p)
            cost = sum(loss(logits, targets[key]) for logits in heads.values())
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step >= steps * 3 // 4 and ((step + 1) % 50 == 0 or step + 1 == steps):
                average.update_parameters(net)
            costs.append(round(cost.item(), 7))
        if (step + 1) % 100 == 0 or step in (0, 19, steps - 1):
            print(step + 1, costs, round(time.monotonic() - start, 1), flush=True)
    return {key: arm[-1].module.state_dict() for key, arm in arms.items()}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history', type=Path)
    cli.add_argument('parent', type=Path)
    cli.add_argument('folder', type=Path)
    cli.add_argument('mode', choices=pattern.MODES)
    args = cli.parse_args()
    torch.set_num_threads(1)
    path = args.folder / (args.mode + '_six.pt')
    if path.exists():
        raise FileExistsError(path)
    panels, mass = pattern.historical(args.history)
    fitted = train(panels, mass, load(args.parent), args.mode, steps=3600, batch=6)
    with path.open('xb') as stream:
        torch.save(fitted, stream)
    path.with_suffix('.sha256').write_text(pattern.digest(path) + '  ' + path.name + '\n')

"""Learn to retrieve high-count cells without any paired examples at evaluation."""
from copy import deepcopy
import time

import torch

from scripts import repeat_percentile_learning as prior
from scripts.repeat_percentile_diversity import Blocks
from scripts.repeat_percentile_range import shift


CUTS = (.05, .1, .15, .2, .3, .4, .5, .6, .7, .8, .85, .9, .925, .95, .975)
TOP = CUTS.index(.9)


def outcomes(y):
    """Probability above each threshold if ties in observed counts break uniformly."""
    if y.ndim != 3 or y.size(1) < 2 or y.size(2) != 6:
        raise ValueError('Require batches of six marker counts')
    # Use integer endpoints so that a threshold on the edge of a tie stays exact.
    n = y.size(1)
    mid, width = prior.ranks(y)
    upper = ((mid + .5*width)*n).round()
    size = (width*n).round()
    cut = torch.tensor([round(c*1000) for c in CUTS], device=y.device)
    return ((1000*upper[..., None]-n*cut)/(1000*size[..., None])).clamp(0, 1)


def screen_score(logits):
    return logits.softmax(-1)[..., TOP+1:].sum(-1).clamp(0, 1)


def screen_loss(logits, truth, *, single=False):
    """Use both cumulative directions to avoid subtraction near one."""
    mass = logits.softmax(-1)
    if single:
        below = mass[..., :TOP+1].sum(-1)
        above = mass[..., TOP+1:].sum(-1)
        truth = truth[..., TOP]
    else:
        below = mass[..., :-1].cumsum(-1)
        above = mass[..., 1:].flip(-1).cumsum(-1).flip(-1)
    loss = -truth*above.clamp_min(1e-30).log() - (1-truth)*below.clamp_min(1e-30).log()
    return loss.mean() if single else .5*(loss.mean() + loss[..., TOP].mean())


def fit(x, y, mass, owners, seed, *, steps=4200, batch=8):
    torch.manual_seed(seed)
    blocks = Blocks(owners, len(mass), seed+229)
    cells = [torch.as_tensor(z, dtype=torch.float32) for z in (x, y)]
    weights = torch.as_tensor(mass, dtype=torch.float32)
    # Construct the preceding arms too, matching the exact study 229 RNG state.
    initial = {arm: prior.Network(arm) for arm in prior.ARMS if arm != 'natural'}
    branches = {}
    for key in ('single', 'natural_screen', 'sorted_screen', 'screen'):
        model = deepcopy(initial['ordinal'])
        opt = torch.optim.AdamW(model.parameters(), lr=.0006)
        branches[key] = (model, opt, torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, steps, eta_min=.00002), torch.optim.swa_utils.AveragedModel(model))

    start = time.monotonic()
    for step in range(steps):
        people = torch.multinomial(weights, batch, replacement=True)
        draw = blocks.draw(people.numpy())
        visible, hidden = (v[draw] for v in cells)
        with torch.random.fork_rng(devices=[]):
            a, b = prior.measure(visible, hidden, step)
        # Reproduce the random draws of the smaller original training control.
        prior.measure(*(v[people] for v in cells), step)
        if (step // 3) % 2 and step % 3:
            a, b = shift(visible, hidden, seed*10000 + step)
        target = outcomes(b)
        losses = []
        for key, (model, opt, schedule, avg) in branches.items():
            features = a.sort(2).values if key == 'sorted_screen' else a
            actual = target
            if key == 'natural_screen':
                features, actual = visible, outcomes(hidden)
            opt.zero_grad(set_to_none=True)
            logits = model(features)[1]
            loss = screen_loss(logits, actual, single=key == 'single')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step >= steps * 3 // 4 and ((step+1) % 50 == 0 or step+1 == steps):
                avg.update_parameters(model)
            losses.append(round(loss.item(), 7))
        if not step or (step+1) % 400 == 0 or step+1 == steps:
            print(step+1, losses, round(time.monotonic()-start, 1), flush=True)
    return {k: v[-1].module.state_dict() for k, v in branches.items()}, blocks.uses

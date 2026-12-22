"""Adapt historical rank networks to the joint CD4/CD8 category log score."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.repeat_percentile_align import prepare
from scripts.repeat_percentile_diversity import Blocks
from scripts.repeat_percentile_learning import measure
from scripts.repeat_percentile_range import shift
from scripts.repeat_sparse_distill import padded
from scripts.repeat_surface_network import GRID


def cutoffs(reference):
    """Match the lower median and first nearest grid value of the four-state test."""
    if reference.ndim != 3 or reference.shape[1:] != (128, 13):
        raise ValueError('Require 128 paired examples in the original padded order')
    med = reference[:, :, 7:9].median(1).values
    grid = torch.as_tensor(GRID[:-1], device=reference.device)
    return (grid-med[:, :, None]).abs().argmin(-1)


def states(counts, index):
    high = counts[:, :, :2] > torch.as_tensor(GRID[:-1], device=counts.device)[index][:, None]
    return high[:, :, 0].long()+2*high[:, :, 1].long()


class StateModel(nn.Module):
    """Add reference category features and a learned shift to the four log probabilities."""

    def __init__(self, base):
        super().__init__()
        self.base = deepcopy(base)
        self.project = nn.Linear(4, 192, bias=False)
        self.adjust = nn.Linear(192, 4)
        for layer in (self.project, self.adjust):
            for value in layer.parameters():
                nn.init.zeros_(value)

    def forward(self, ref, query, index, *, explicit):
        context = F.one_hot(states(ref[:, :, 7:], index), num_classes=4).float()
        embedding = self.project(context if explicit else torch.zeros_like(context))
        # Use the inherited feature construction and retain its normalized output.
        # Only the first 128 tokens can serve as attention keys in this network.
        hidden = []
        first = self.base.project.register_forward_hook(
            lambda module, args, value: value+F.pad(embedding, (0, 0, 0, query.size(1))))
        last = self.base.output[0].register_forward_hook(
            lambda module, args, value: hidden.append(value))
        try:
            cdf = self.base(*padded(ref, query))[:, :, :2]
        finally:
            first.remove()
            last.remove()
        selected = index[:, None, :, None].expand(-1, query.size(1), -1, 1)
        high = (1.-cdf.gather(-1, selected).squeeze(-1)).clamp(1.e-5, 1.-1.e-5)
        a, b = high.unbind(-1)
        prob = torch.stack(((1.-a)*(1.-b), a*(1.-b), (1.-a)*b, a*b), dim=-1)
        return prob.log()+self.adjust(hidden[0])


def train(parent, x, y, mass, owners, seed, *, steps=1200):
    """Use matched training episodes in both arms and average the final quarter."""
    if x.shape != y.shape or x.shape != (len(owners), 256, 6) or steps < 1:
        raise ValueError('Require 256-cell paired historical blocks and a positive budget')
    batches = Blocks(owners, len(mass), seed+229)
    cells = [torch.as_tensor(v, dtype=torch.float32) for v in (x, y)]
    weights = torch.as_tensor(mass, dtype=torch.float32)
    branches = {}
    for key in ('masked', 'explicit'):
        model = StateModel(parent).train()
        opt = torch.optim.AdamW([dict(params=model.base.parameters(), lr=3.e-5),
                                 dict(params=model.project.parameters(), lr=5.e-4),
                                 dict(params=model.adjust.parameters(), lr=5.e-4)])
        decay = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: .55+.45*np.cos(np.pi*t/steps))
        branches[key] = model, opt, decay, torch.optim.swa_utils.AveragedModel(model)
    torch.manual_seed(seed)
    for step in range(steps):
        block = batches.draw(torch.multinomial(weights, 2, replacement=True).numpy())
        order = torch.stack([torch.randperm(256) for _ in block])
        visible, hidden = (v[block[:, None], order] for v in cells)
        if step % 3 and (step//3) % 2:
            visible, hidden = shift(visible, hidden, seed*10000+step)
        else:
            visible, hidden = measure(visible, hidden, step)
        ref, query, target = prepare(visible, hidden)
        index = cutoffs(ref)
        labels = states(target, index)
        for key, (model, opt, decay, avg) in branches.items():
            opt.zero_grad(set_to_none=True)
            logits = model(ref, query, index, explicit=key == 'explicit')
            if step == 0:
                if key == 'masked':
                    initial = logits.detach()
                elif not torch.equal(initial, logits):
                    raise ArithmeticError('Initial predictions differ between arms')
            loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            decay.step()
            if step >= steps*3//4 and ((step+1) % 50 == 0 or step+1 == steps):
                avg.update_parameters(model)
    return {name: branch[-1].module.state_dict() for name, branch in branches.items()}

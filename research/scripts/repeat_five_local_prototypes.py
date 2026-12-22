"""Adapt external protein profiles using only cells inside a training fold."""
from copy import deepcopy
import hashlib

import numpy as np
import torch

from scripts.repeat_five_cumulative import center, ranks
from scripts.repeat_five_grid import GRID
from scripts.repeat_five_ordinal import bins

METHODS = ('adapted_source', 'adapted_marker', 'adapted_disabled', 'adapted_local',
           'adapted_pooled', 'adapted_rotated', 'adapted_first', 'adapted_joint')


def fit_inputs(x, y, order, excluded):
    """Remove whole blocks before computing any visible feature or response statistic."""
    n = len(x)
    if (len(excluded) not in (1, 2) or len(set(excluded)) != len(excluded)
            or not set(excluded) <= set(range(4)) or x.shape != (n, 128, 5)
            or y.shape != (n, 128, 6) or order.shape != (4, n, 32)
            or order.dtype.kind not in 'iu'
            or not np.all(np.sort(order.transpose(1, 0, 2).reshape(n, 128)) == np.arange(128))):
        raise ValueError('Require a simultaneous one- or two-block exclusion')
    keep = np.ones((n, 128), dtype=bool)
    for block in excluded:
        keep[np.arange(n)[:, None], order[block]] = False
    retained = tuple(z[keep].reshape(n, -1, z.shape[2]) for z in (x, y))
    if any(not np.isfinite(z).all() or z.min() < 0 for z in retained):
        raise ValueError('Invalid retained count')
    return retained


def initial(model, x, y):
    """Use exactly 16 ordered summaries even for the short 48- and 64-cell contexts."""
    n = y.size(1)
    if n == 96:
        return model.initial(x, y)
    if n not in (48, 64) or x.size(1) <= n:
        raise ValueError('Require 48, 64 or 96 measured rows and at least one query')
    stride = n//16
    summary = y.sort(1).values[:, stride-1::stride].flatten(1).log1p()/4
    mid, tie = ranks(x)
    log = x.log1p()
    mean = log.mean(1, keepdim=True)
    sd = log.std(1, keepdim=True).clamp_min(.15)
    shifted = log-mean
    positive = (x > 0).to(x.dtype).mean(1, keepdim=True)
    encoded = torch.cat((log/4, shifted, shifted/sd, center(shifted, 2), 2*mid-1, tie,
                         mean.expand_as(x)/4, sd.expand_as(x), positive.expand_as(x),
                         summary[:, None].expand(-1, x.size(1), -1)), dim=2)
    h = model.start(encoded)
    h = h+model.blocks[0](h)
    h = h+model.pool(torch.cat([h.mean(1, keepdim=True), h.std(1, keepdim=True)], 2))
    for layer in model.blocks[1:]:
        h = h+layer(h)
    h = model.norm(h)
    a, b = (.25*model.maps(h).tanh()).chunk(2, dim=2)
    return a, b, .3*model.head(h).reshape(len(x), x.size(1), 6, 16), bins(y)[0]


def predict(model, x, y):
    n = y.size(1)
    a, b, raw, labels = initial(model, x, y)
    shared, local, _ = model.update(a[:, :n], b[:, :n], raw[:, :n], labels, 3)
    correction = a[:, n:]@shared + b[:, n:]@local
    logits = raw[:, n:]+correction.reshape_as(raw[:, n:])
    membership, coords = model.components(4*torch.cat((a, b), dim=2), y)
    return model.correct(logits, coords, membership, labels, 'joint')[0]


def loss(logits, reference, target):
    """Retain the training grid's quarter pseudocount at each support size."""
    grid = torch.as_tensor(GRID, device=logits.device)
    width = grid.to(logits.dtype).log1p()
    prior = (width[:-1]+width[1:])/(2*width[-1])
    frequency = (reference.unsqueeze(-1) <= grid[:-1]).sum(1).to(logits.dtype)
    level = (frequency+.25*prior)/(reference.size(1)+.25)
    coverage = (16*level.unsqueeze(-2)-torch.arange(16, device=logits.device)[:, None]).clamp(0, 1)
    cdf = (logits.softmax(-1).transpose(1, 2)@coverage).transpose(1, 2)
    truth = (target.unsqueeze(-1) <= grid[:-1]).to(logits.dtype)
    return ((cdf-truth).square()@width.diff()).mean(), cdf


def adapt(original, x, y, seed, steps=128):
    n = x.size(1)
    if (len(x) < 8 or n not in (64, 96, 128) or x.shape != (len(y), n, 5)
            or y.shape[1:] != (n, 6) or steps < 1):
        raise ValueError('Expected paired cells from at least eight people')
    context = {64: 48, 96: 64, 128: 96}[n]
    model = deepcopy(original).float().train()
    visible, hidden = x.float(), y.float()
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=.00005)
    trace = []
    for _ in range(steps):
        ids = torch.randperm(len(x), generator=gen)[:8, None]
        order = torch.rand(8, n, generator=gen).argsort(1)
        measured = hidden[ids, order]
        support = measured[:, :context]
        opt.zero_grad(set_to_none=True)
        logits = predict(model, visible[ids, order], support)
        value, _ = loss(logits, support, measured[:, context:])
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        stamp = hashlib.sha256(ids.numpy().tobytes()+order.numpy().tobytes()).hexdigest()
        trace.append((stamp, value.item()))
    return model.state_dict(), trace

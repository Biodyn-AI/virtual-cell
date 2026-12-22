"""Adapt the predictive law formed after averaging two networks' logits."""
from copy import deepcopy
import hashlib

import torch

from scripts.repeat_five_local_prototypes import GRID, loss, predict


METHODS = ('paired_source', 'paired_marker', 'paired_disabled', 'paired_local',
           'paired_pooled', 'paired_rotated', 'paired_first', 'paired_joint')


def paired_loss(a, b, measured, held):
    """Equal parts total squared error and half the distinct-pair difference loss."""
    if a.shape != b.shape or a.shape[:-1] != held.shape or held.size(1) < 2:
        raise ValueError('Require matching distributions and at least two queries')
    total, cdf = loss((a+b)*.5, measured, held)
    grid = torch.as_tensor(GRID, device=a.device)
    error = cdf-(held[..., None] <= grid[:-1]).to(cdf.dtype)
    # The unbiased variance equals half the mean squared pairwise difference.
    # This avoids generating a quadratic number of pairs for each parameter update.
    contrast = (error.var(1, correction=1)@grid.to(a.dtype).log1p().diff()).mean()
    return .5*(total+contrast)


def adapt_pair(originals, x, y, steps=128):
    """Keep both study 553 draw streams and share the two batches of each update."""
    n = x.size(1)
    if (len(originals) != 2 or len(x) < 8 or n not in (64, 96, 128)
            or x.shape != (len(y), n, 5) or y.shape[1:] != (n, 6) or steps < 1):
        raise ValueError('Require two starts and complete paired rows from at least eight people')
    context = {64: 48, 96: 64, 128: 96}[n]
    models = [deepcopy(net).float().train() for net in originals]
    visible, hidden = x.float(), y.float()
    streams = [torch.Generator().manual_seed(seed) for seed in (47001, 47002)]
    optimizers = [torch.optim.AdamW(net.parameters(), lr=.00005) for net in models]
    histories = [[], []]
    for _ in range(steps):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        for gen, trace in zip(streams, histories, strict=True):
            ids = torch.randperm(len(x), generator=gen)[:8, None]
            order = torch.rand(8, n, generator=gen).argsort(1)
            profiles, counts = visible[ids, order], hidden[ids, order]
            paired = counts[:, :context]
            a, b = [predict(net, profiles, paired) for net in models]
            value = paired_loss(a, b, paired, counts[:, context:])
            # Accumulate half of each gradient before the two independent clips.
            (.5*value).backward()
            stamp = hashlib.sha256(ids.numpy().tobytes()+order.numpy().tobytes()).hexdigest()
            trace.append((stamp, value.item()))
        for model, opt in zip(models, optimizers, strict=True):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
    return [net.state_dict() for net in models], histories

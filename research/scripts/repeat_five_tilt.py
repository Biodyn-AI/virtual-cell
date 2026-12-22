"""Correct ordinal protein distributions using measured residuals on the count grid."""
from copy import deepcopy
import hashlib
import math

import torch
from torch.nn.functional import pad
from scripts.repeat_five_categorical import solve
from scripts.repeat_five_cumulative import Cumulative, replay
from scripts.repeat_five_grid import cdf
from scripts.repeat_surface_network import GRID

METHODS = ('tilt_source','tilt_first','tilt_second','tilt_plain',
           'tilt_half','tilt_shared','tilt_private','tilt_joint')


def masses(logits, reference):
    """Intersect all 16 rank bins with the 65 count intervals, including overflow."""
    boundaries = torch.as_tensor(GRID, device=logits.device)
    logged = boundaries.to(logits.dtype).log1p()
    prior = .5 * (logged[1:] + logged[:-1]) / logged[-1]
    measured = (reference.unsqueeze(-1) <= boundaries[:-1]).sum(1)
    levels = (measured.to(logits.dtype) + .25 * prior) / (reference.size(1) + .25)
    lo = torch.arange(16, dtype=logits.dtype, device=logits.device)[:, None] / 16
    right = torch.minimum(lo + 1/16, pad(levels, (0, 1), value=1.).unsqueeze(-2))
    left = torch.maximum(lo, pad(levels, (1, 0)).unsqueeze(-2))
    intervals = 16 * (right - left).clamp_min(0)
    return (logits.softmax(-1).transpose(1, 2) @ intervals).transpose(1, 2)


def adjust(probability, residual, scale):
    widths = torch.as_tensor(GRID, device=probability.device).to(probability.dtype).log1p().diff()
    direction = (residual * widths).flip(-1).cumsum(-1).flip(-1)
    change = pad(direction * scale, (0, 1))
    # Keep zero-probability outcomes exactly zero, including at the support edges.
    weighted = probability * (change - change.amax(-1, keepdim=True)).exp()
    return weighted.cumsum(-1)[..., :-1] / weighted.sum(-1, keepdim=True)


def risk(prediction, y):
    edges = torch.as_tensor(GRID, device=y.device)
    observed = (y.unsqueeze(-1) <= edges[:-1]).to(prediction.dtype)
    return ((prediction - observed).square() @ edges.to(prediction.dtype).log1p().diff()).mean()


def criterion(outputs, reference, counts):
    shifted, plain = outputs
    if counts.shape != shifted.shape[:-1] or reference.shape[1] not in (96,128):
        raise ValueError('Require matching training counts and 96 or 128 reference cells')
    return .5 * (risk(shifted, counts) + risk(plain, counts))


class Tilt(Cumulative):
    def __init__(self):
        super().__init__()
        self.strength = torch.nn.Parameter(torch.full((6, 1), -math.log(3.)))

    def forward(self, x, y):
        n = y.shape[1]
        a, b, base, labels = self.initial(x, y)
        common, local, _ = self.update(a[:, :n], b[:, :n], base[:, :n], labels, 3)
        logits = base + (a @ common + b @ local).reshape_as(base)
        prob = masses(logits, y)
        original = prob.cumsum(-1)[..., :-1]
        grid = torch.as_tensor(GRID[:-1], device=y.device)
        error = (y.unsqueeze(-1) <= grid).to(prob.dtype) - original[:, :n]
        a, b = [pad(v, (0, 1), value=.25) for v in (a, b)]
        u, v = solve(a[:, :n], b[:, :n], error.flatten(2), True, True)
        correction = (a[:, n:] @ u + b[:, n:] @ v).reshape_as(original[:, n:])
        return adjust(prob[:, n:], correction, 8 * self.strength.sigmoid()), original[:, n:]


def _verified(a, b, r, shared, local):
    """Check elimination using a single block system of normal equations."""
    u, v = solve(a, b, r, shared, local)
    first = a if shared else torch.zeros_like(a)
    second = b if local else torch.zeros_like(b)
    design = torch.cat((first.flatten(0, 1), torch.block_diag(*second)), 1)
    gram = design.T @ design + torch.eye(design.shape[1], dtype=design.dtype)
    ref = torch.linalg.solve(gram, design.T @ r.flatten(0, 1))
    gap = (torch.cat([u, v.flatten(0, 1)]) - ref).abs().max()
    return u, v, float(gap)


@torch.no_grad()
def estimate(model, panels, paired):
    """Evaluate arbitrary query lengths without mixing or padding participants."""
    n = paired.size(1)
    if paired.dtype != torch.float64:
        raise ValueError('Forecast replay requires double precision')
    parts = [model.initial(x[None], y[None]) for x, y in zip(panels, paired, strict=True)]
    support = tuple(torch.cat([v[:, :n] for v in batch]) for batch in zip(*parts))
    common, private, history = model.update(*support, 3)
    gap = replay(model, *support, history)
    a, b, initial, _ = support
    logits = initial + (a @ common + b @ private).reshape_as(initial)
    grid = torch.as_tensor(GRID[:-1])
    residual = (paired.unsqueeze(-1) <= grid).double() - cdf(logits.softmax(-1), paired)
    a, b = [pad(v, (0, 1), value=.25) for v in (a, b)]
    solutions = {}
    for key in ('joint','shared','private'):
        u, v, err = _verified(a, b, residual.flatten(2), key != 'private', key != 'shared')
        solutions[key] = (u, v)
        gap = max(gap, err)
    widths = grid.new_tensor(GRID, dtype=paired.dtype).log1p().diff()
    # Row t contributes to each interval up to and including threshold t.
    transform = torch.tril(torch.ones(64, 65, dtype=paired.dtype)) * widths[:, None]
    outputs = []
    for i, (a, b, initial, _) in enumerate(parts):
        a, b = a[0,n:], b[0,n:]
        change = a @ common + b @ private[i]
        raw = initial[:,n:] + change.reshape(1, -1, 6, 16)
        y = paired[i:i+1]
        p = masses(raw, y)[0]
        direct = cdf(raw.softmax(-1), y)[0]
        plain = p.cumsum(-1)[..., :-1]
        gap = max(gap, float((plain-direct).abs().max()), float((p.sum(-1)-1.).abs().max()))
        a, b = [pad(v, (0, 1), value=.25) for v in (a, b)]
        row = dict(plain=plain)
        for key in ('joint','half','shared','private'):
            u, v = solutions['joint' if key == 'half' else key]
            error = (a @ u + b @ v[i]).reshape_as(plain)
            scale = (4 if key == 'half' else 8) * model.strength.sigmoid()
            q = adjust(p, error, scale)
            independent = (p.log() + (error @ transform)*scale).softmax(-1).cumsum(-1)[..., :-1]
            gap = max(gap, float((independent-q).abs().max()))
            row[key] = q
        outputs.append(row)
    if not gap < 1e-9:
        raise ArithmeticError('Direct count correction mismatch')
    return outputs, gap


def adapt(original,x,y,seed,steps=128):
    """Reuse the participant and cell draws of study 501."""
    if len(x)<8 or x.shape!=(len(y),128,5) or y.shape[1:]!=(128,6) or steps<1:
        raise ValueError('Only paired examples from a single cohort are eligible')
    model=deepcopy(original).float().train()
    visible,hidden=x.float(),y.float()
    gen=torch.Generator().manual_seed(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.00005)
    trace=[]
    for _ in range(steps):
        ids=torch.randperm(len(x),generator=gen)[:8,None]
        order=torch.rand(8,128,generator=gen).argsort(1)
        opt.zero_grad(set_to_none=True)
        measured=hidden[ids,order]
        outputs=model(visible[ids,order],measured[:,:96])
        loss=criterion(outputs,measured[:,:96],measured[:,96:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        stamp=hashlib.sha256(ids.numpy().tobytes()+order.numpy().tobytes()).hexdigest()
        trace.append((stamp,loss.item()))
    return model.state_dict(),trace

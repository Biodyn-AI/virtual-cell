"""Learn which reference cells to use within and across ordinal protein bins."""
import math

import torch
from torch import nn

from scripts.repeat_five_cumulative import Cumulative, replay
from scripts.repeat_surface_network import GRID

METHODS = ('retrieval_source', 'retrieval_first', 'retrieval_second', 'retrieval_plain',
           'retrieval_half', 'retrieval_rotated', 'retrieval_no_profile', 'retrieval_joint')


def starting_weights(p, labels):
    """Split each bin's mass among its n/16 references, sharing ties evenly."""
    return (p.transpose(1, 2) @ labels.permute(0, 2, 3, 1)) * (16 / labels.size(1))


def _smooth(empirical, n):
    grid = torch.as_tensor(GRID, device=empirical.device, dtype=empirical.dtype).log1p()
    prior = .5 * (grid[1:] + grid[:-1]) / grid[-1]
    return (n * empirical + .25 * prior) / (n + .25)


def distribution(weights, y):
    edges = torch.as_tensor(GRID[:-1], device=y.device)
    events = (y.transpose(1, 2).unsqueeze(-1) <= edges).to(weights.dtype)
    return _smooth((weights @ events).transpose(1, 2), y.size(1))


def _posterior(weights, score):
    weighted = weights * score.exp()
    return weighted / weighted.sum(-1, keepdim=True)


class Retrieval(Cumulative):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(32, 6*8, bias=False)
        self.key = nn.Linear(38, 6*8, bias=False)

    def compatibility(self, features, y, profile=True):
        n = y.size(1)
        measured = y.log1p()
        z = (measured - measured.mean(1, keepdim=True)) / measured.std(1, keepdim=True).clamp_min(.15)
        reference = torch.cat((features[:, :n], z if profile else torch.zeros_like(z)), -1)
        q = self.query(features[:, n:]).unflatten(-1, (6, 8)).transpose(1, 2)
        k = self.key(reference).unflatten(-1, (6, 8)).transpose(1, 2)
        return 4 * torch.tanh((q @ k.transpose(-2, -1)) / (4 * math.sqrt(8)))

    def forward(self, x, y):
        n = y.size(1)
        a, b, initial, labels = self.initial(x, y)
        common, local, _ = self.update(a[:, :n], b[:, :n], initial[:, :n], labels, 3)
        logits = initial[:, n:]
        logits = logits + (a[:, n:] @ common + b[:, n:] @ local).reshape_as(logits)
        base = starting_weights(logits.softmax(-1), labels)
        score = self.compatibility(4 * torch.cat((a, b), -1), y)
        return distribution(_posterior(base, score), y), distribution(base, y)


def _check_row(model, features, p, labels, y):
    """Independently integrate each marker by sorting and scanning its references."""
    n = y.size(1)
    base = starting_weights(p, labels)
    counts, ids = y.transpose(1, 2).contiguous().sort(-1)
    edges = torch.as_tensor(GRID[:-1]).expand(1, 6, -1).contiguous()
    stop = torch.searchsorted(counts, edges, right=True)
    # Interpolate the unweighted rank bins directly at unsmoothed empirical levels.
    fraction = (stop.to(p.dtype).unsqueeze(-1) * (16/n) - torch.arange(16, dtype=p.dtype)).clamp(0, 1)
    plain = (p.transpose(1, 2) @ fraction.transpose(-2, -1)).transpose(1, 2)
    row = {'plain': distribution(base, y)[0]}
    gap = max(float((base.sum(-1)-1).abs().max()),
              float((row['plain']-_smooth(plain, n)[0]).abs().max()))
    score = model.compatibility(features, y)
    controls = dict(joint=score, half=.5*score, rotated=score.roll(1, -1),
                    no_profile=model.compatibility(features, y, profile=False))
    for key, correction in controls.items():
        row[key] = distribution(_posterior(base, correction), y)[0]
        alternative = (base.log() + correction).softmax(-1)
        ordered = alternative.gather(-1, ids.unsqueeze(-2).expand_as(alternative))
        prefix = nn.functional.pad(ordered.cumsum(-1), (1, 0))
        cdf = prefix.gather(-1, stop.unsqueeze(-2).expand(-1, -1, p.size(1), -1))
        verified = _smooth(cdf.transpose(1, 2), n)[0]
        gap = max(gap, float((row[key] - verified).abs().max()))
    return row, gap


@torch.no_grad()
def estimate(model, panels, paired):
    """Fit the shared terms together, then process each variable-length query block."""
    if paired.dtype != torch.float64:
        raise ValueError('Forecast replay requires double precision')
    n = paired.size(1)
    parts = [model.initial(x[None], y[None]) for x, y in zip(panels, paired, strict=True)]
    support = tuple(torch.cat([v[:, :n] for v in group]) for group in zip(*parts))
    common, private, history = model.update(*support, 3)
    gap = replay(model, *support, history)
    outputs = []
    for i, (a, b, initial, labels) in enumerate(parts):
        change = a[:, n:] @ common + b[:, n:] @ private[i]
        logits = initial[:, n:] + change.reshape_as(initial[:, n:])
        features = 4 * torch.cat((a, b), -1)
        row, error = _check_row(model, features, logits.softmax(-1), labels, paired[i:i+1])
        outputs.append(row)
        gap = max(gap, error)
    if not gap < 1e-9:
        raise ArithmeticError('Reference distribution replay mismatch')
    return outputs, gap

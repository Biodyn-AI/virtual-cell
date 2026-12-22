"""Extend the Pattern projection with within-specimen ranks or existing log and z values."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


def _ranks(values):
    rows = values.transpose(1, 2).contiguous()
    ordered = rows.sort(dim=-1).values
    left = torch.searchsorted(ordered, rows)
    right = torch.searchsorted(ordered, rows, right=True)
    # The midpoint of the empirical CDF jump is (left + right) / (2 * n).
    n = rows.size(-1)
    scaled = torch.cat((left + right - n, right - left), dim=1).to(values.dtype) / n
    return scaled.transpose(1, 2)


def features(x, ranks):
    """Use all visible cells but only the first 128 measured target rows."""
    if (x.ndim != 3 or x.size(1) < 128 or x.size(2) != 76 or not x.is_floating_point()
            or not isinstance(ranks, bool)):
        raise ValueError('Expected Pattern inputs with 76 columns, 128 paired rows and a Boolean mode')
    if ranks:
        visible = _ranks(x[:, :, :7])
        paired = _ranks(x[:, :128, 21:27])
    else:
        # Pattern puts scaled log counts and their z scores next to one another.
        visible = x[:, :, :14]
        paired = x[:, :128, 21:33]
    return torch.cat((visible, F.pad(paired, (0, 0, 0, x.size(1)-128))), dim=2)


class RankProjection(nn.Module):
    def __init__(self, original, ranks):
        super().__init__()
        self.original = original
        self.ranks = ranks
        self.extra = nn.Linear(26, 96, bias=False, device=original.weight.device, dtype=original.weight.dtype)
        nn.init.zeros_(self.extra.weight)

    def forward(self, x):
        extra = features(x, self.ranks)
        return self.original(x) + self.extra(extra)


def adapted(net, ranks: bool):
    """Preserve the original network and start with exactly its predictions."""
    if (not isinstance(net.project, nn.Linear) or net.project.weight.shape != (96, 76)
            or not isinstance(ranks, bool)):
        raise ValueError('Expected the original Pattern projection and a Boolean mode')
    copy = deepcopy(net)
    copy.project = RankProjection(copy.project, ranks).train(copy.project.training)
    return copy

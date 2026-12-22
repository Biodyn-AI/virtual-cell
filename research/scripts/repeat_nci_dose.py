"""Shared nine-position growth forecasts from historical dose grids."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.repeat_nci_combination_neural import exchange_order


def references(x, names):
    """NCI independent action, a near-control anchor and the lower single agent."""
    a, b = [x[:, [names.index(k) for k in (s+'_low', s, s+'_high')]] for s in ('a','b')]
    a, b = a[:, :, None], b[:, None, :]
    lower = torch.minimum(a, b)
    independent = torch.where(lower < 0, lower, a.clamp_max(100)*b.clamp_max(100)/100)
    return torch.stack((independent, torch.full_like(lower, 80.), lower), -1)


class Surface(nn.Module):
    """Forecast each dose from a convex reference mixture plus an additive residual."""

    def __init__(self, names, x, ordered, *, swap=None):
        super().__init__()
        self.names, self.ordered = names, ordered
        self.swap = exchange_order(names) if swap is None else swap
        pooled = torch.cat((x, x[:, self.swap]))
        self.register_buffer('mean', pooled.mean(0))
        self.register_buffer('scale', pooled.std(0).clamp_min(.01))
        self.model = nn.Sequential(
            nn.Linear(len(names), 128), nn.SiLU(), nn.Linear(128, 128),
            nn.SiLU(), nn.Dropout(.10), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 36))

    def forward(self, x):
        z = ((x-self.mean)/self.scale).clamp(-8, 8)
        out = self.model(torch.cat((z, z[:, self.swap]))).view(-1, 3, 3, 4)
        forward, reverse = out.chunk(2)
        # Keep identical batch shapes, dropout and initialization for the order control.
        response = forward if self.ordered else (forward+reverse.transpose(1, 2))*.5
        weights = response[:, :, :, 1:].softmax(-1)
        return (weights*references(x, self.names)).sum(-1) + 10.*response[:, :, :, 0]


def objective(pred, truth, mode):
    if mode == 'center':
        return F.smooth_l1_loss(pred[:,1,1], truth[:,1,1])
    if mode not in ('half', 'ordered', 'equal', 'recorded'):
        raise ValueError('Unknown dose supervision')
    loss = F.smooth_l1_loss(pred, truth, reduction='none')
    if mode in ('equal', 'recorded'):
        return loss.mean()
    # The center occurs once in the full sum and seven more times below.
    return (loss.sum((1,2)) + 7*loss[:,1,1]).mean()/16


def fit(x, growth, query, names, mode, seed, *, epochs=34, batch=2048, swap=None):
    if (growth.shape != (len(x),3,3) or x.shape[1] != len(names) or query.shape[1] != len(names)
            or not all(np.isfinite(a).all() for a in (x, growth, query))):
        raise ValueError('Require matching complete historical grids and predictors')
    torch.manual_seed(seed)
    train, target, test = [torch.as_tensor(a, dtype=torch.float32) for a in (x, growth, query)]
    model = Surface(names, train, mode in ('ordered', 'recorded'), swap=swap)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0025, weight_decay=.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00012)
    for _ in range(epochs):
        for draw in torch.randperm(len(x)).split(batch):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(train[draw]), target[draw], mode)
            loss.backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    with torch.inference_mode():
        return model(test).numpy()

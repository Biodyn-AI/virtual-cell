"""Predict a recorded division using a probability for each half hour until the split."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from scripts.repeat_live_relative import image_ranks


def intervals(lag, frames_per_hour):
    """Negative lags denote unresolved tracks and receive the primary no-split class."""
    if (frames_per_hour not in (2, 4) or lag.ndim != 1 or not len(lag)
            or lag.dtype.kind not in 'iu' or lag.min() < -1 or lag.max() > 2*frames_per_hour):
        raise ValueError('Require split lags within two hours or unresolved or no split')
    width = frames_per_hour//2
    return (np.maximum(lag.astype(np.int64), 0)+width-1)//width


def design(x, field, query, recorded):
    """Fit scaling on the pilot only and compute ranks separately within each image."""
    if x[:, 0].max()+2 > query[:, 0].min() or x.shape[1] != query.shape[1]:
        raise ValueError('All pilot horizons must end by the earliest query')
    def matrix(rows, labels):
        return np.column_stack((rows[:, 1:], image_ranks(rows, labels)[0])).astype(np.float32)
    train, test = matrix(x, field), matrix(query, recorded)
    center = train.mean(0, dtype=np.float64).astype(np.float32)
    scale = train.std(0, dtype=np.float64).clip(1.e-6).astype(np.float32)
    for block in (train, test):
        block -= center
        block /= scale
        np.clip(block, -5., 5., out=block)
    return train, test


def fit_pair(x, y, query, seed, *, steps=None):
    """Fit the binary and time-resolved networks to identical rows and dropout masks."""
    if (len(x) != len(y) or x.ndim != 2 or query.ndim != 2 or x.shape[1] != query.shape[1]
            or y.ndim != 1 or not len(y) or y.dtype.kind not in 'ui' or y.min() < 0 or y.max() > 4):
        raise ValueError('Expected chronological features and split interval labels')
    if steps is None:
        steps = max(256, (6*len(y)+1023)//1024)
    torch.manual_seed(seed)
    train, test = [torch.as_tensor(v, dtype=torch.float32) for v in (x, query)]
    counts = np.bincount(y, minlength=5)+1
    hidden = nn.Sequential(nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Dropout(.1),
                           nn.Linear(64, 64), nn.SiLU(), nn.Dropout(.1))
    forecasts = []
    for labels, mass in [(y > 0, np.array([counts[0], counts[1:].sum()])), (y, counts)]:
        head = nn.Linear(64, len(mass))
        with torch.no_grad():
            head.weight.zero_()
            head.bias.copy_(torch.tensor(np.log(mass/mass.sum())))
        net = nn.Sequential(deepcopy(hidden), head)
        target = torch.as_tensor(labels, dtype=torch.long)
        optimizer = torch.optim.AdamW(net.parameters(), lr=.003)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, steps), eta_min=.00015)
        torch.manual_seed(seed+1000)
        estimates = []
        # Zero steps is the test of equal pre-training probabilities in both branches.
        for step in range(steps+1):
            if step in (3*steps//4, steps):
                net.eval()
                with torch.inference_mode():
                    probabilities = [net(q).softmax(-1)[:, 1:].sum(1) for q in test.split(8192)]
                    estimates.append(torch.cat(probabilities).double().numpy())
                net.train()
            if step == steps:
                break
            indices = torch.randint(len(target), (1024,))
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(net(train[indices]), target[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
        forecasts.append(np.mean(estimates, axis=0))
    return np.column_stack(forecasts)

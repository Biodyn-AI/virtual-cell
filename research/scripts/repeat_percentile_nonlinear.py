"""Predict conditional errors in direct antibody forecasts across historical cohorts."""
import numpy as np
import torch
from torch import nn

from scripts.repeat_percentile_cell_weights import BASE, EXPERTS
from scripts.repeat_percentile_score import percentile


def _standardize(x, floor):
    return (x - x.mean(0)) / np.maximum(x.std(0), floor)


def context(p, local, counts, anchor):
    """Organize the predictors into expert, reference and visible-cell blocks."""
    n = len(counts)
    if (p.shape != (len(BASE), n, 6) or local.shape != (n, 6, 5)
            or counts.shape != (n, 6) or anchor.shape != (n, 6) or n < 2):
        raise ValueError('Expected aligned direct estimates, local summaries and visible counts')
    differences = p[[BASE.index(k) for k in EXPERTS]].transpose(1, 2, 0) - anchor[:, :, None]
    level = 4 * (anchor - .5)
    marker = np.broadcast_to(np.eye(6), (n, 6, 6))
    # Normalize scarce reference information separately for each target marker.
    relative = np.dstack((local, local[:, :, 2] - anchor))
    reference = _standardize(relative, [.2, .05, .05, .03, .05, .05])
    log_counts = _standardize(np.log1p(counts.astype(float)), .15)
    total = _standardize(np.log1p(counts.sum(1, dtype=float)), .15)
    visible = np.column_stack((level, log_counts, 4*(percentile(counts)-.5), total))
    cell = np.broadcast_to(visible[:, None], (n, 6, 19))
    features = np.dstack((marker, level, abs(level), 20*differences, reference, cell))
    if not np.isfinite(features).all():
        raise ValueError('Require finite inputs')
    return features.clip(-4, 4).astype(np.float32)


def mask_context(features, arm, order):
    """Leave direct estimates intact, shuffling whole rows for the negative control."""
    x = features.copy()
    if arm == 'no_local':
        x[:, :, 20:26] = 0
    elif arm == 'no_cell':
        x[:, :, 26:] = 0
    elif arm == 'shuffled':
        if order.dtype.kind not in 'ui' or not np.array_equal(np.sort(order), np.arange(len(x))):
            raise ValueError('Require a full permutation of the participant')
        x[:, :, 20:] = features[order, :, 20:]
    elif arm != 'nonlinear':
        raise ValueError('Unknown context comparison')
    return x


def sample(lengths, receiving, rng):
    """Draw the same number of queries per source site without reading recipient rows."""
    if receiving not in lengths or len(lengths) < 3:
        raise ValueError('Require a known receiving site and at least two sources')
    draws = []
    for site, people in lengths.items():
        if site == receiving:
            continue
        i = rng.integers(len(people))
        draws.append((site, i, rng.choice(people[i], size=96, replace=False)))
    return draws


class Residual(nn.Module):
    """One bounded calibration function, shared between all six target markers."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(45, 32), nn.SiLU(), nn.Dropout(.1),
                                    nn.Linear(32, 16), nn.SiLU())
        self.output = nn.Linear(16, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features):
        return .04 * torch.tanh(self.output(self.hidden(features)).squeeze(-1))


def centered_loss(prediction, residual):
    """Only within-person differences affect the complete group's projected ranks."""
    error = prediction - residual
    return (error - error.mean(dim=1, keepdim=True)).square().mean()

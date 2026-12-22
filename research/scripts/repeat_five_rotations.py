"""Rotate reference labels out of the neural inputs before predicting their ranks."""
import numpy as np
from scipy.stats import rankdata
import torch

from scripts.repeat_five_shared import predict
from scripts.repeat_percentile_projection import project


METHODS = ('direct', 'conditioned', 'untrained_pool', 'shared', 'matched', 'context')


def rank32(y):
    if y.shape[1:] != (32,6):
        raise ValueError('Require a 32-cell group')
    return (rankdata(y, method='average', axis=1)-.5)/32


def outputs(models, x, paired, separate):
    direct, individual, earlier, shared, matched, context = models
    if not separate:
        return torch.stack([m(x, paired)[0] for m in models], 1)
    panels = list(x)
    singles = [torch.cat([m(z[None], y[None])[0] for z,y in zip(panels,paired,strict=True)])
               for m in (direct,individual)]
    pooled = [torch.stack(predict(m, panels, paired)) for m in (earlier,shared,matched)]
    return torch.stack([*singles, *pooled, torch.stack(context.issue(panels,paired))], 1)


@torch.inference_mode()
def fold(networks, x, y, block, *, separate=False):
    """The prediction functions have no access to the labels held out of this fold."""
    if (block not in range(4) or x.shape != (len(x),128,5) or y.shape != (len(x),128,6)
            or len(networks) != 2 or not len(x)):
        raise ValueError('Expected paired groups of 128 and a valid block')
    kept = np.flatnonzero(np.arange(128)//32 != block)
    held = np.arange(32)+32*block
    visible = torch.as_tensor(x[:, np.r_[kept,held]], dtype=torch.float64)
    paired = torch.as_tensor(y[:, kept], dtype=torch.float64)
    first,second = [outputs(m,visible,paired,separate) for m in networks]
    return np.array([[project(p) for p in person] for person in ((first+second)/2).numpy()])


def rotate(models, x, y):
    forecasts = np.concatenate([fold(models,x,y,b) for b in range(4)], axis=2)
    targets = np.concatenate([rank32(group) for group in np.split(y,4,axis=1)], axis=1)
    return forecasts, targets


def verify(forecasts, targets, y):
    """Check target ranks by direct pairs, and average losses block by block."""
    if (forecasts.shape != (len(y), 6, 128, 6) or targets.shape != (len(y),128,6)
            or not np.isfinite(forecasts).all() or forecasts.min()<0 or forecasts.max()>1):
        raise ValueError('Unexpected rotations')
    losses = []
    for block in range(4):
        rows = slice(block*32, (block+1)*32)
        a,b = y[:, rows, None], y[:, None, rows]
        expected = ((a>b)+.5*(a==b)).mean(axis=2)
        if not np.array_equal(expected,targets[:,rows]):
            raise ValueError('Different held-cell ranks')
        estimates = forecasts[:,:,rows]
        if np.max(abs(estimates.mean(2)-.5))>2e-12:
            raise ValueError('Invalid mean')
        losses.append(np.mean((estimates-expected[:,None])**2,axis=(0,2)))
    return np.mean(losses,axis=0)

"""Choose a convex combination by predicting held blocks of paired calibration cells."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
import torch

from scripts.repeat_sparse_distill import sparse
from scripts.repeat_surface_score import GRID, WIDTHS

RULES = ('person', 'marker', 'conditional')


@torch.inference_mode()
def student_folds(students, x, y):
    """Match the four Kumo reference splits, using four historical student networks."""
    if x.shape != (128, 7) or y.shape != (128, 6) or not students:
        raise ValueError('Require 128 paired rows and trained networks')
    mask = torch.arange(128)[None, :] // 32 != torch.arange(4)[:, None]
    ref = torch.as_tensor(np.column_stack((x, y)), dtype=torch.float32)
    train = ref.expand(4, -1, -1)[mask].reshape(4, 96, 13)
    held = ref[:, :7].reshape(4, 32, 7)
    pred = torch.stack([sparse(net, train, held) for net in students]).mean(0)
    return pred.reshape(128, 6, 64).numpy()


def coefficients(y, historical, local):
    """The squared score of H + w (L-H) equals score(H) - 2aw + dw²."""
    if (y.shape != (128, 6) or historical.shape != (128, 6, 64) or local.shape != historical.shape
            or any(not (p.min() >= 0 and p.max() <= 1 and np.diff(p).min() >= -1e-5)
                   for p in (historical, local))):
        raise ValueError('Require valid held forecasts on every paired cell')
    residual = np.subtract(y[..., None] <= GRID[:-1], historical, dtype=float)
    step = np.subtract(local, historical, dtype=float)
    return (residual * step) @ WIDTHS, step**2 @ WIDTHS


def weights(x, y, query, historical, local):
    """Shrink the noisier estimates toward the next coarser fit in score units."""
    if x.shape != (128, 7) or query.shape != (len(query), 7) or not len(query):
        raise ValueError('Unexpected visible inputs')
    if any(v.dtype.kind not in 'ui' or v.min() < 0 for v in (x, y, query)):
        raise ValueError('Expected unsigned or nonnegative integer counts')
    a, d = coefficients(y, historical, local)
    person = np.clip((a.mean() + .01 * .25) / (d.mean() + .01), 0, 1)
    marker = np.clip((a.mean(0) + .03 * person) / (d.mean(0) + .03), 0, 1)

    logged = np.log1p(x.astype(float))
    scale = logged.std(0).clip(.3)
    distance = cdist(np.log1p(query.astype(float)) / scale, logged / scale, 'sqeuclidean')
    kernel = softmax(-distance / 10, axis=1)
    conditional = ((kernel @ a + .06 * marker) / (kernel @ d + .06)).clip(0, 1)
    return {name: np.broadcast_to(value, conditional.shape)
            for name, value in zip(RULES, (person, marker, conditional), strict=True)}


def blend(historical, local, weight):
    if (historical.shape != local.shape or weight.shape != historical.shape[:-1]
            or not (weight.min() >= 0 and weight.max() <= 1)):
        raise ValueError('Need one convex combination per marker and cell')
    return ((1 - weight[..., None]) * historical + weight[..., None] * local).astype(np.float32)

"""Within-person rank controls using sixteen paired reference cells."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata


NAMES = ("local_ridge", "local_kernel", "local_nearest", "local_scale",
         "local_linear_update", "local_kernel_update")


def _nearest(distances, ranks):
    """Split only the remaining places equally among ties at the fourth neighbor."""
    boundary = np.partition(distances, 3, axis=1)[:, 3:4]
    closer = distances < boundary
    tied = distances == boundary
    share = (4 - closer.sum(1, keepdims=True)) / tied.sum(1, keepdims=True)
    return (closer + tied * share) @ ranks / 4.


def predict(x, y, query, pooled):
    """Pooled predictions must correspond to the sixteen references followed by query."""
    x, y, query, pooled = map(np.asarray, (x, y, query, pooled))
    if (x.shape != (16, 6) or y.shape != x.shape or query.ndim != 2 or query.shape[1] != 6
            or len(query) < 2 or any(a.dtype.kind not in "ui" or a.min() < 0 for a in (x, y, query))):
        raise ValueError("Expected 16 paired cells and at least two queries with six integer counts")
    if (pooled.shape != (16 + len(query), 6) or pooled.dtype.kind not in "uif"
            or not (pooled.min() >= 0 and pooled.max() <= 1)):
        raise ValueError("Expected pooled reference and query predictions in [0, 1]")
    pooled = pooled.astype(np.float64, copy=False)
    ranks = (rankdata(y, axis=0) - .5) / 16
    logs = np.log1p(np.vstack([x, query]).astype(np.float64))
    features = (logs - logs[:16].mean(0)) / np.maximum(logs.std(0), .15)

    # Solve once for the six rank targets and the six pooled-model residuals.
    targets = np.column_stack([ranks, ranks - pooled[:16]])
    targets -= targets.mean(0)
    ref = features[:16]
    linear = features[16:] @ np.linalg.solve(ref.T @ ref + 16*np.eye(6), ref.T @ targets)

    distances = cdist(features, ref, metric="sqeuclidean")
    kernel = np.exp(-distances / 12.)
    # Center both axes with the reference feature mean, including the query rows.
    kernel -= kernel[:16].mean(0)
    kernel -= kernel.mean(1, keepdims=True)
    smooth = kernel[16:] @ np.linalg.solve(kernel[:16] + np.eye(16), targets)

    centered = pooled - pooled[:16].mean(0)
    slope = ((centered[:16] * (ranks - .5)).sum(0) + .5) / ((centered[:16]**2).sum(0) + .5)
    forecasts = (linear[:, :6], smooth[:, :6], _nearest(distances[16:], ranks),
                 centered[16:] * slope, pooled[16:] + linear[:, 6:], pooled[16:] + smooth[:, 6:])
    return {name: (p - p.mean(0) + .5).clip(0, 1) for name, p in zip(NAMES, forecasts, strict=True)}

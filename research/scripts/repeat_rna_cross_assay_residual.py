"""Transfer a median RNA forecast correction using only labeled genes in a donor assay."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata


def ranks(features):
    """Map each observed feature to its within-assay fractional rank, preserving ties."""
    features = np.asarray(features, dtype=float)
    if features.ndim != 2 or not len(features) or not np.isfinite(features).all():
        raise ValueError("Expected finite gene-by-feature measurements")
    return rankdata(features, method="average", axis=0) / len(features)


def correct(source_features, target_features, truth, source_anchor, target_anchor, *,
            neighbors=64, shrink=.5):
    """Correct a fixed forecast by the typical donor residual among similar early states."""
    x, q = np.asarray(source_features), np.asarray(target_features)
    y, a, b = (np.asarray(z, dtype=float) for z in (truth, source_anchor, target_anchor))
    if (x.ndim != 2 or q.ndim != 2 or x.shape[1] != q.shape[1] or x.shape[1] == 0
            or a.shape != (len(x),) or y.shape != a.shape or b.shape != (len(q),)
            or not 1 <= neighbors <= len(x) or not 0 <= shrink <= 1
            or not all(np.isfinite(z).all() for z in (x,q,y,a,b))
            or any(np.any((z < 0) | (z > 1)) for z in (y,a,b))):
        raise ValueError("Expected aligned finite features and source/target fractions")
    tree = cKDTree(x)
    count = min(neighbors+1, len(x))
    distances, indices = tree.query(q, k=np.arange(1,count+1), workers=1)
    # Stabilize fraction-dependent residual scale near 0 and 1 while retaining the
    # directly observed fractional unit when the assays have comparable anchors.
    donor_scale = np.sqrt(np.maximum(.01, a*(1-a)))
    receiving_scale = np.sqrt(np.maximum(.01, b*(1-b)))
    source_residual = (y-a)/donor_scale
    residual = np.median(source_residual[indices[:, :neighbors]], axis=1)
    if count > neighbors:
        # A tree and a brute-force search can choose different donors at a tied
        # boundary. Include the whole tied group, independently of storage order.
        radius = distances[:, neighbors-1]
        tolerance = 1e-12*np.maximum(1., radius)
        tied = np.flatnonzero(distances[:, neighbors] <= radius+tolerance)
        for i in tied:
            group = tree.query_ball_point(q[i], radius[i]+tolerance[i])
            residual[i] = np.median(source_residual[group])
    return np.clip(b+shrink*receiving_scale*residual, 0, 1)

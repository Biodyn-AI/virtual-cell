"""Fit historical RNA-stability probes using a shared decomposition per training fold."""

import numpy as np
from scipy.linalg import eigh


def regularization_path(train, target, query, penalties):
    """Return original-unit ridge predictions, standardizing features on this fold alone."""
    x = np.asarray(train, dtype=float)
    y = np.asarray(target, dtype=float)
    future = np.asarray(query, dtype=float)
    alpha = np.asarray(penalties, dtype=float)
    if x.ndim != 2 or y.shape != (len(x),) or future.ndim != 2 or future.shape[1] != x.shape[1]:
        raise ValueError("Incompatible historical examples or feature dimensions")
    if not all(np.isfinite(v).all() for v in (x,y,future,alpha)) or (alpha<=0).any():
        raise ValueError("Expected finite values and positive penalties")
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale==0] = 1.
    x = (x-center)/scale
    gram = x.T @ x
    eigenvalues, vectors = eigh(gram)
    coefficients = vectors @ ((vectors.T @ (x.T @ (y-y.mean())))[:,None] / (eigenvalues[:,None]+alpha))
    return ((future-center)/scale) @ coefficients + y.mean()

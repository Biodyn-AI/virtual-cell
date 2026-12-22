"""Learn separate division weights for image incidence and individual risk."""

import numpy as np

from scripts.repeat_live_separate import _images, _solve


def moments(prob, field, hour, y):
    """Compute each recording's Brier quadratic, preserving its actual image sizes."""
    p, image, counts, _ = _images(prob, field, hour)
    y = np.asarray(y, dtype=float)
    if y.shape != (len(p),) or not np.isin(y, [0., 1.]).all():
        raise ValueError("Require one binary outcome per cell")
    fields, unit = np.unique(field, return_inverse=True)
    parts = np.empty((len(fields), 2, p.shape[1], p.shape[1]))
    means = np.column_stack([np.bincount(image, weights=c-y) for c in p.T]) / counts[:, None]
    # Expand the means to cells so a small image contributes less than a large one.
    order = np.argsort(unit, kind='stable')
    for i, rows in enumerate(np.split(order, np.bincount(unit).cumsum()[:-1])):
        level = means[image[rows]]
        contrast = p[rows] - y[rows, None] - level
        parts[i, 0] = level.T @ level / len(rows)
        parts[i, 1] = contrast.T @ contrast / len(rows)
    return parts


def weights(parts, draws, *, separate=True):
    """Average simplex solutions over whole-recording bootstrap multiplicities."""
    draws = np.asarray(draws, dtype=float)
    if (draws.ndim != 2 or not draws.size or draws.shape[1] != len(parts)
            or not np.all(draws >= 0) or not np.all(draws.sum(1) == len(parts))
            or not np.equal(draws, np.floor(draws)).all()):
        raise ValueError("Require a full set of recording counts for each draw")
    # Average fits, not the resampled objectives. The latter converges to the
    # original unbagged fit and retains its sensitivity to individual recordings.
    fit = np.zeros(parts.shape[1:3])
    for counts in draws:
        level, contrast = np.tensordot(counts / len(parts), parts, axes=1)
        if separate:
            fit[0] += _solve(level)
            fit[1] += _solve(contrast)
        else:
            fit += _solve(level + contrast)
    return fit / len(draws)

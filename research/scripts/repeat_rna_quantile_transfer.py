"""Transfer RNA quantile forecasts with separate weights for location and shape."""

import numpy as np


def combine_quantiles(predictions, center_weights, shape_weights):
    """Combine medians and centered quantiles on a symmetric, median-inclusive grid."""
    predictions = np.asarray(predictions, dtype=float)
    if predictions.ndim != 3 or predictions.shape[2] % 2 != 1:
        raise ValueError("Expected gene by model by odd-length quantile grid")
    if not np.isfinite(predictions).all() or np.any(np.diff(predictions, axis=2) < 0):
        raise ValueError("Quantiles must be finite and ordered")
    center_weights, shape_weights = (np.asarray(weights, dtype=float)
                                     for weights in (center_weights, shape_weights))
    for weights in (center_weights, shape_weights):
        if (weights.shape != (predictions.shape[1],) or np.any(weights < 0)
                or not np.isclose(weights.sum(), 1., atol=1e-12, rtol=0)):
            raise ValueError("Supply one nonnegative weight per model summing to one")
    medians = predictions[:, :, predictions.shape[2] // 2]
    center = medians @ center_weights
    shape = np.einsum("gmq,m->gq", predictions - medians[:, :, None], shape_weights)
    return center[:, None] + shape


def component_gains(base_loss, center_only_loss, shape_only_loss, both_loss):
    """Allocate the full loss reduction by averaging both orders of substitution."""
    center = ((base_loss - center_only_loss) + (shape_only_loss - both_loss)) / 2
    shape = ((base_loss - shape_only_loss) + (center_only_loss - both_loss)) / 2
    return center, shape

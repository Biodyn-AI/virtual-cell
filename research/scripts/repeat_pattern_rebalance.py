"""Adapt the 64-pattern probabilities using an independently fitted count predictor."""
import numpy as np

from scripts.repeat_pattern_target import BITS, normalize, product


def reference(x, y):
    """High count levels in the common historical panel that excludes CD69."""
    if (x.ndim != 3 or x.shape != y.shape or x.shape[1:] != (256, 6)
            or any(t.dtype.kind not in 'ui' or t.min() < 0 for t in (x, y))):
        raise ValueError('Require historical 256-cell count panels')
    high = np.quantile(np.concatenate((x, y), axis=2), .9, axis=1)
    return np.quantile(high, .9, axis=0)


def weight(x, query, y, prior):
    """A specimen with unusually high counts relies more on its calibrated marginal forecasts."""
    if (x.shape != (128, 7) or query.shape != (768, 7) or y.shape != (128, 6)
            or prior.shape != (12,) or not (np.isfinite(prior).all() and prior.min() >= 0)
            or any(t.dtype.kind not in 'ui' or t.min() < 0 for t in (x, query, y))):
        raise ValueError('Require visible counts, 128 paired examples and historical scale')
    visible = np.delete(np.vstack((x, query)), 4, axis=1)
    high = np.r_[np.quantile(visible, .9, axis=0), np.quantile(y, .9, axis=0)]
    excess = np.maximum(0., np.log1p(high)-np.log1p(prior))
    return float(-np.expm1(-excess.mean()))


def transfer(law, target):
    """Iterative proportional fitting preserves the source's conditional odds ratios."""
    current = normalize(law)
    if target.shape != (len(current), 6) or not (0 <= target.min() <= target.max() <= 1):
        raise ValueError('Require six marginal probabilities per cell')
    if np.max(np.abs(current @ BITS-target)) <= 1e-12:
        return current
    # Guard against underflow in the original neural probabilities.
    current = normalize(np.maximum(current, 1e-30))
    output = np.empty_like(current)
    active = np.arange(len(current))
    for _ in range(1024):
        for j in range(6):
            bins = current.reshape(len(active), -1, 2, 1 << j)
            totals = bins.sum(axis=(1, 3))
            wanted = np.column_stack((1-target[active,j], target[active,j]))
            scale = np.divide(wanted, totals, out=np.zeros_like(totals), where=totals > 0)
            bins *= scale[:, None, :, None]
        done = np.max(np.abs(current @ BITS-target[active]), axis=1) < 1e-10
        output[active[done]] = current[done]
        if done.all():
            return normalize(output)
        if done.any():
            active, current = active[~done], current[~done]
    raise ValueError('Marginal calibration failed to converge')


def forecasts(joint, direct, matched, w):
    if not 0 <= w <= 1 or joint.shape != matched.shape or direct.shape != matched.shape:
        raise ValueError('Different cell or pattern shape or invalid weight')
    target = np.clip(normalize(matched) @ BITS, 0., 1.)
    initial = np.clip(normalize(joint) @ BITS, 0., 1.)
    desired = (1-w)*initial + w*target
    return dict(always=transfer(joint, target), half=transfer(joint, (target+initial)/2),
                direct_rebalanced=transfer(direct, desired),
                rebalanced_product=product(desired), rebalance=transfer(joint, desired))

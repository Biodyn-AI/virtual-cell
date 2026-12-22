"""Estimate the personal offset from an out-of-participant count forest."""
import numpy as np
from scipy.optimize import isotonic_regression
from scripts.repeat_five_forest import partitions, forest_cdf, reference_forest, validate
from scripts.repeat_five_pooling import PRIOR
from scripts.repeat_surface_score import GRID, WIDTHS

METHODS = ('offset_peer', 'offset_complete', 'offset_half', 'offset_shared',
           'offset_threshold', 'offset_rotated', 'offset_flat', 'offset_joint')


def predict(x, y, query, person, trees=64):
    """Use peers only for the forest, including all splits and leaf counts."""
    if (len(x) < 2 or not 0 <= person < len(x) or x.shape != (len(x), 128, 5)
            or y.shape != (len(x), 128, 6) or not len(query) or query.shape != (len(query), 5)
            or any(v.dtype.kind not in 'iu' or v.min() < 0 for v in (x, y, query))):
        raise ValueError('Require aligned counts for at least two people')
    keep = np.arange(len(x)) != person
    train = x[keep].reshape(-1, 5).astype(float)
    outcomes = y[keep].reshape(-1, 6)
    test = np.vstack((x[person], query)).astype(float)
    splits = partitions(np.log1p(train), outcomes, np.log1p(test), True, trees)
    estimate = forest_cdf(outcomes, splits)
    validate(estimate, len(test))
    rows = np.array([0, 127, 128, 128 + len(query)//2, len(test)-1])
    selected = np.column_stack((splits[:, :len(train)], splits[:, len(train)+rows]))
    gap = abs(estimate[rows] - reference_forest(outcomes, selected)).max()
    if gap > 1e-12:
        raise ArithmeticError('Forest and direct leaf averages disagree')
    flat = (outcomes[:, :, None] <= GRID[:-1]).mean(0)
    observed = y[person, :, :, None] <= GRID[:-1]
    return estimate[128:].mean(0), observed - estimate[:128], flat, observed - flat, float(gap)


def shrink(r):
    """Estimate the fraction of squared shifts exceeding reference sampling noise."""
    mean = r.mean(1)
    n = r.shape[1]
    second = mean**2
    signal = second - r.var(1, ddof=1)/n
    # Sum each observation times the mean of all the others.
    distinct = np.einsum('ijkl,ijkl->ikl', r, (r.sum(1, keepdims=True)-r)/(n-1))/n
    gap = abs(signal-distinct).max()
    if gap > 1e-12:
        raise ArithmeticError('Distinct-pair identity failed')

    def fraction(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=b > 0).clip(0, 1)

    a, b = signal.sum(0), second.sum(0)
    marker_a, marker_b = a @ WIDTHS, b @ WIDTHS
    return (mean, fraction(marker_a, marker_b), float(fraction(marker_a.sum(), marker_b.sum())),
            fraction(a, b), float(gap))


def project(values):
    """Check weighted isotonic projection against the max-min interval formula."""
    projected = np.empty_like(values, dtype=float)
    widths = np.r_[0., WIDTHS.cumsum()]
    length = widths[None, 1:] - widths[:-1, None]
    gap = 0.
    for index in np.ndindex(values.shape[:-1]):
        row = values[index]
        fitted = isotonic_regression(row, weights=WIDTHS).x
        totals = np.r_[0., (row * WIDTHS).cumsum()]
        sums = totals[None, 1:] - totals[:-1, None]
        averages = np.divide(sums, length, out=np.full_like(sums, np.inf), where=length > 0)
        right = np.minimum.accumulate(averages[:, ::-1], axis=1)[:, ::-1]
        direct = np.maximum.accumulate(right, axis=0).diagonal()
        gap = max(gap, abs(fitted-direct).max())
        projected[index] = fitted.clip(0, 1)
    if gap > 1e-11:
        raise ArithmeticError('Isotonic solutions disagree')
    return (128*projected + .25*PRIOR)/128.25, float(gap)


def adjust(base, residual, flat, raw):
    mean, marker, shared, threshold, gap = shrink(residual)
    offset, flat_marker, _, _, flat_gap = shrink(raw)
    joint = marker[:, None]
    values = np.stack((base, base + mean, base + .5*mean, base + shared*mean,
                       base + threshold*mean, base + np.roll(mean, 1, axis=0)*joint,
                       flat + offset*flat_marker[:, None], base + mean*joint), axis=1)
    limits, check = project(values)
    info = dict(multiplier=marker.tolist(), shared=shared, threshold=threshold.tolist(),
                flat=flat_marker.tolist(), pair_gap=max(gap, flat_gap), projection_gap=check)
    return limits, info

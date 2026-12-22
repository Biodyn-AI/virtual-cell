"""Use disjoint physical cultures to estimate reproducibility of RNA decay slopes."""
import numpy as np


def slope_moments(covariance):
    """Derive covariance of successive differences, averaging over culture assignments."""
    cov = np.asarray(covariance)
    if cov.shape[-2:] not in ((6, 6), (9, 9)):
        raise ValueError("Expected three physical cultures at two or three times")
    total, signal = [], []
    for j in range(0, cov.shape[-1], 3):
        within = cov[..., j:j+3, j:j+3]
        diagonal = np.trace(within, axis1=-2, axis2=-1)
        total.append(diagonal / 3)
        signal.append((within.sum(axis=(-2, -1)) - diagonal) / 6)
    def cross(a, b):
        return cov[..., 3*a:3*a+3, 3*b:3*b+3].mean(axis=(-2, -1))
    def ratio(a, b):
        return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)
    early_total = total[0] + total[1] - 2*cross(0, 1)
    early_signal = signal[0] + signal[1] - 2*cross(0, 1)
    metrics = dict(early_total=early_total, early_signal=early_signal,
                   early_reliability=ratio(early_signal, early_total))
    if cov.shape[-1] == 9:
        late_total = total[1] + total[2] - 2*cross(1, 2)
        late_signal = signal[1] + signal[2] - 2*cross(1, 2)
        outer_terms = cross(1, 2) - cross(0, 2) + cross(0, 1)
        disjoint, shared = outer_terms - signal[1], outer_terms - total[1]
        corrected_scale = np.sqrt(np.maximum(early_signal, 0) * np.maximum(late_signal, 0))
        observed_scale = np.sqrt(np.maximum(early_total, 0) * np.maximum(late_total, 0))
        metrics.update(late_total=late_total, late_signal=late_signal,
                       late_reliability=ratio(late_signal, late_total),
                       shared_middle_covariance=shared, disjoint_middle_covariance=disjoint,
                       shared_middle_correlation=ratio(shared, observed_scale),
                       disjoint_middle_correlation=ratio(disjoint, observed_scale),
                       middle_measurement_noise=total[1]-signal[1],
                       temporal_slope=ratio(disjoint, early_signal),
                       corrected_temporal_correlation=ratio(disjoint, corrected_scale))
    return metrics


def resampled_moments(log_fractions, chromosomes, draws=32768, seed=10507, adjust_for=None):
    """Use sufficient statistics to resample whole chromosomes while weighting genes equally."""
    matrix = np.asarray(log_fractions).reshape(len(chromosomes), -1)
    if not np.isfinite(matrix).all() or len(matrix) < 2:
        raise ValueError("Need at least two completely measured genes")
    if adjust_for is not None:
        rate = np.asarray(adjust_for, dtype=float)
        if rate.shape != (len(matrix),) or not np.isfinite(rate).all() or np.ptp(rate) == 0:
            raise ValueError("Need one finite, varying external rate per gene")
        matrix = np.column_stack([matrix, rate])

    def moments(covariance):
        if adjust_for is not None:
            # Partial covariance is exactly the covariance of the residuals of
            # fitting each log fraction to the external rate in this draw.
            cross = covariance[..., :-1, -1]
            variance = covariance[..., -1:, -1:]
            outer = cross[..., :, None] * cross[..., None, :]
            covariance = covariance[..., :-1, :-1] - np.divide(
                outer, variance, out=np.zeros_like(outer), where=variance > 0)
        return slope_moments(covariance)
    groups, ix, n = np.unique(chromosomes, return_inverse=True, return_counts=True)
    # Center before accumulating second moments for numerical stability.
    matrix = matrix - matrix.mean(axis=0)
    width = matrix.shape[1]
    sums = np.zeros((len(n), width))
    products = np.zeros((len(n), width, width))
    np.add.at(sums, ix, matrix)
    for g in range(len(n)):
        part = matrix[ix == g]
        products[g] = part.T @ part
    direct = moments(np.cov(matrix, rowvar=False))
    samples = {key: np.empty(draws) for key in direct}
    rng = np.random.default_rng(seed)
    for start in range(0, draws, 256):
        size = min(256, draws-start)
        weights = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=size)
        count = weights @ n
        first = weights @ sums
        second = (weights @ products.reshape(len(n), -1)).reshape(size, width, width)
        cov = (second-first[:, :, None]*first[:, None, :]/count[:, None, None])/(count-1)[:, None, None]
        for key, values in moments(cov).items():
            samples[key][start:start+size] = values
    table = {}
    for key, point in direct.items():
        finite = samples[key][np.isfinite(samples[key])]
        table[key] = dict(estimate=float(point) if np.isfinite(point) else None,
                          interval=np.quantile(finite, [.025,.975]).tolist() if len(finite) else None,
                          valid_draws=len(finite))
    return table

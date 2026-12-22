"""Translate independent HeLa RNA concentration series into signed two-hour changes."""
import numpy as np


def signed_two_hour_change(concentrations):
    """Fit log2 change through time zero using the three- and six-hour control contrasts.

    Input columns are treated at 3 h, its baseline, treated at 6 h, its baseline.
    Contrasts lacking positive measurements have no finite log ratio.
    """
    amounts = np.asarray(concentrations, dtype=float)
    if amounts.ndim != 2 or amounts.shape[1] != 4:
        raise ValueError('Expected paired three-hour and six-hour concentrations')
    after, before = amounts[:, ::2], amounts[:, 1::2]
    valid = np.isfinite(after) & np.isfinite(before) & (after > 0) & (before > 0)
    log_change = np.log2(np.where(valid, after, 1.)) - np.log2(np.where(valid, before, 1.))
    times = np.array([3., 6.])
    denominator = valid @ (times**2)
    return np.divide(2 * (log_change @ times), denominator,
                     out=np.full(len(amounts), np.nan), where=denominator > 0)


def center_source_rates(source_rates, training):
    """Center each independent source and limit extremes using only its calibration genes."""
    rates, training = np.asarray(source_rates, dtype=float), np.asarray(training)
    if rates.ndim != 2 or training.dtype != bool or training.shape != (len(rates),):
        raise ValueError('Expected a training-gene mask and a gene-by-source matrix')
    centered = np.full_like(rates, np.nan)
    for i, column in enumerate(rates.T):
        observed = column[training & np.isfinite(column)]
        if observed.size:
            low, middle, high = np.quantile(observed, [.01, .5, .99])
            centered[:, i] = np.where(np.isfinite(column), np.clip(column, low, high) - middle, np.nan)
    return centered


def average_available(rates):
    """Give observed source estimates equal weight and return zero if all are missing."""
    rates = np.asarray(rates, dtype=float)
    if rates.ndim != 2:
        raise ValueError('Expected per-gene source columns')
    valid = np.isfinite(rates)
    return np.where(valid, rates, 0).sum(axis=1) / np.maximum(valid.sum(axis=1), 1)

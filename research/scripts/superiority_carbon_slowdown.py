"""Estimate the remaining movement of a measured isotope distribution."""

import numpy as np
from scipy.optimize import brentq


def _increment_ratio(rate, current_interval, next_interval):
    if rate == 0:
        return next_interval / current_interval
    return (
        np.exp(-rate * current_interval)
        * np.expm1(-rate * next_interval)
        / np.expm1(-rate * current_interval)
    )


def relaxation(times, distribution, future):
    t = np.asarray(times, dtype=float)
    y = np.asarray(distribution, dtype=float)
    if (
        t.ndim != 1
        or y.ndim != 2
        or len(t) != len(y)
        or len(t) < 3
        or not np.isfinite(t).all()
        or not np.isfinite(future)
        or np.any(np.diff(t) <= 0)
        or future <= t[-1]
    ):
        raise ValueError(
            "Provide at least three ordered observations and a later forecast time"
        )
    if not np.isfinite(y).all() or y.min() < 0 or not np.allclose(y.sum(1), 1):
        raise ValueError(
            "Isotope fractions must be finite and sum to one per observation"
        )
    early, recent = np.diff(y[-3:], axis=0)
    old_size, new_size = np.linalg.norm(early), np.linalg.norm(recent)
    if min(old_size, new_size) < 1e-12:
        return y[-1].copy()
    alignment = np.clip(np.dot(early, recent) / (old_size * new_size), 0.0, 1.0)
    first, second = np.diff(t[-3:])
    ratio = new_size / old_size
    # The ratio of integrated slopes accounts for unequal sampling intervals.
    if ratio >= second / first:
        rate = 0.0
    else:
        rate = brentq(
            lambda k: _increment_ratio(k, first, second) - ratio, 0.0, 700.0 / first
        )
    movement = alignment * _increment_ratio(rate, second, future - t[-1])
    decreasing = recent < 0
    if np.any(decreasing):
        movement = min(movement, np.min(-y[-1, decreasing] / recent[decreasing]))
    return np.maximum(0.0, y[-1] + movement * recent)

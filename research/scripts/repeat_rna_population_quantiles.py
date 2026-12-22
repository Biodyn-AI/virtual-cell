"""Use the observed population of genes to forecast the distribution of later label fractions."""

import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata


def replace_marginal(order, fractions):
    """Assign sorted fractions according to gene ranks, averaging positions tied in the forecast."""
    order, fractions = np.asarray(order), np.asarray(fractions)
    if (order.ndim != 1 or not order.size or order.shape != fractions.shape
            or not np.isfinite(order).all() or not np.isfinite(fractions).all()):
        raise ValueError("Provide two aligned vectors of finite values")
    return np.interp(rankdata(order) - 1, np.arange(len(order)), np.sort(fractions))


def forecast_distribution(fractions, first_hour, second_hour, target_hour, mode):
    """Extrapolate empirical quantiles across three clocks and return a bounded, ordered distribution."""
    fractions = np.asarray(fractions)
    if (fractions.ndim != 2 or fractions.shape[1] != 3 or not len(fractions)
            or not np.isfinite(fractions).all() or np.any((fractions < 0) | (fractions > 1))):
        raise ValueError("Provide one row per gene with three labeled fractions")
    if not np.isfinite([first_hour, second_hour, target_hour]).all() or not 0 < first_hour < second_hour < target_hour:
        raise ValueError("Observation and target hours must increase after washout")
    early, middle, late = np.sort(fractions, axis=0).T
    horizon = target_hour - second_hour
    steps = horizon / (second_hour - first_hour)
    if mode == "linear":
        extrapolated = late + steps * (late - middle)
    elif mode in ("log_recent", "log_overall"):
        previous, periods = (middle, steps) if mode == "log_recent" else (early, horizon / second_hour)
        log_late = np.log(np.maximum(late, 1e-8))
        extrapolated = np.exp(np.minimum(0., log_late + periods * (log_late - np.log(np.maximum(previous, 1e-8)))))
    elif mode == "logit":
        odds_late = logit(np.clip(late, 1e-8, 1 - 1e-8))
        odds_middle = logit(np.clip(middle, 1e-8, 1 - 1e-8))
        extrapolated = expit(odds_late + steps * (odds_late - odds_middle))
    else:
        raise ValueError(f"Unknown population forecast {mode}")
    # Quantiles at adjacent ranks can cross when their historical slopes differ.
    return np.sort(np.clip(extrapolated, 0, 1))

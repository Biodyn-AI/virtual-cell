"""Evaluate and combine the pooled TabDPT rank regression with the isolated inputs."""
import numpy as np

from scripts.repeat_percentile_expanded import NAMES as EARLIER
from scripts.repeat_percentile_regret import optimize


NAMES = EARLIER + ['cohort_dpt', 'cohort_dpt_centered']


def estimate(model, x, y, query):
    """Use every labeled row as context for each of the eight feature orders."""
    if (x.ndim != 2 or x.shape[1] != 18 or y.shape != (len(x),) or len(x) < 2
            or query.ndim != 2 or query.shape[1] != 18 or not len(query)
            or not np.isfinite(x).all() or not np.isfinite(query).all()
            or not (y.min() >= 0 and y.max() <= 1)):
        raise ValueError('Require 18 visible features and one normalized target per pair')
    if np.ptp(y) == 0.:
        return np.full(len(query), .5)
    model.fit(x, y)
    raw = model.predict(query, n_ensembles=8, context_size=len(x), batch_size=16384,
                        seed=42, output_type='mean')
    values = np.asarray(raw, dtype=float)
    if values.shape != (len(query),) or not np.isfinite(values).all():
        raise ValueError('Incomplete TabDPT estimate')
    return values


def fit(history, receiving, labels):
    """Fit on the other cohorts only, excluding the two pooled TabICLv2 terms in the control."""
    if receiving not in history or list(labels) != NAMES:
        raise ValueError('Require receiving cohort and ordered isolated forecasts')
    source = np.stack([v for k, v in history.items() if k != receiving])
    prior = np.full(len(NAMES), 1./len(NAMES))
    keep = np.array([i for i, k in enumerate(NAMES)
                     if k not in ('cohort_tabicl', 'cohort_tabicl_centered')])
    return dict(dpt_replace=optimize(source, prior, keep=keep, uniform=True)[0],
                dpt_joint=optimize(source, prior, uniform=True)[0])

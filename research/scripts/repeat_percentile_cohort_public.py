"""Form the pooled TabICLv2 task and restore participant-specific estimates."""
import numpy as np

from scripts.repeat_percentile_cohort_controls import features
from scripts.repeat_percentile_score import percentile


def pool(x, y, query):
    """Use only the 128 paired examples to define each person's training ranks."""
    if len(x) < 2 or len(x) != len(y) or len(x) != len(query) or any(t.shape != (128, 6) for t in y):
        raise ValueError('Require a full reference bank per participant')
    blocks = [features(a, b) for a, b in zip(x, query)]
    return (np.vstack([v[:128] for v in blocks]), np.vstack([percentile(t) for t in y]),
            np.vstack([v[128:] for v in blocks]))


def center(raw, lengths):
    """Split first, then center the unbounded means independently within each person."""
    if (raw.shape != (sum(lengths), 6) or not np.isfinite(raw).all()
            or len(lengths) < 2 or min(lengths) < 2):
        raise ValueError('Require one row per query in the original participant order')
    return [np.stack((v.clip(0, 1), (v-v.mean(0)+.5).clip(0, 1)))
            for v in np.split(raw, np.cumsum(lengths)[:-1])]

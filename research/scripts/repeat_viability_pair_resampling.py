"""Resample complete training pairs, keeping repeated selections as separate occurrences."""
import numpy as np


def draw(pairs, screens, rng):
    """Return original row indices and one new label per draw of an unordered pair."""
    if pairs.ndim != 1 or not len(pairs) or screens.shape != pairs.shape:
        raise ValueError('Require one pair and one screen per training grid')
    blocks = []
    for screen in np.unique(screens):
        rows = np.flatnonzero(screens == screen)
        keys = np.unique(pairs[rows])
        for key in rng.choice(keys, size=len(keys), replace=True):
            blocks.append(rows[pairs[rows] == key])
    return np.concatenate(blocks), np.repeat(np.arange(len(blocks)), list(map(len, blocks)))

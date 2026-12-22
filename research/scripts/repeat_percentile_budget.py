"""Paired information comparisons with disjoint reference groups per budget."""
import numpy as np


SIZES = (16, 32, 64, 128)


def blocks():
    for size in SIZES:
        for index in np.arange(128).reshape(-1, size):
            yield size, index


def comparisons(values):
    """Average the 15 group losses per person without averaging predictions."""
    if (values.ndim != 3 or values.shape[1:] != (15, 6) or not len(values)
            or not np.isfinite(values).all()):
        raise ValueError('Require 15 groups of six marker losses per person')
    loss = values.mean(2)
    budgets = np.array([size for size, _ in blocks()])
    summary = np.column_stack([loss[:, budgets == k].mean(1) for k in SIZES])
    pairs = {f'{SIZES[i]}_{SIZES[j]}':summary[:, [i, j]]
             for i, j in ((0, 1), (1, 2), (2, 3), (0, 3))}
    pairs['first16_128'] = loss[:, [0, -1]]
    pairs['best16_128'] = np.column_stack([loss[:, :8].min(1), loss[:, -1]])
    return summary, pairs

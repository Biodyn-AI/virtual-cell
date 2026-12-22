"""Summarize low-dose control dispersion while excluding the focal pair."""
from collections import defaultdict

import numpy as np


def controls(rows, lows):
    """Count drugs once, keeping the input order and representing absent panels explicitly."""
    keys = ['experiment', 'line', 'plate', 'first', 'second']
    if (not rows.columns.is_unique or not set(keys).issubset(rows.columns)
            or not len(rows) or lows.shape != (len(rows), 2) or not np.isfinite(lows).all()
            or rows[keys].isna().any().any()):
        raise ValueError('Require a complete panel key and two measured low singles per grid')
    panels = defaultdict(dict)
    records = list(rows[keys].itertuples(index=False, name=None))
    for row, values in zip(records, lows, strict=True):
        if row[3] == row[4]:
            raise ValueError('Require two different agents')
        panel = panels[row[:3]]
        for drug, value in zip(row[3:], values, strict=True):
            if panel.setdefault(drug, value) != value:
                raise ValueError('Inconsistent controls within one panel')
    output = np.zeros((len(rows), 4))
    for i, row in enumerate(records):
        other = np.array([v for k, v in panels[row[:3]].items() if k not in row[3:]])
        output[i, 0] = len(other)
        if len(other) >= 3:
            location = np.median(other)
            output[i, 1:] = 1., location, np.median(abs(other-location))
    return output

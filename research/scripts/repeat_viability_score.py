"""Paired comparisons for full three-by-three viability forecasts."""
from itertools import combinations

import numpy as np
import pandas as pd

from scripts.repeat_nci_surface_assignment import _intervals


def field(names):
    """Expand only the rival set, retaining a reproducible order for asymmetric weights."""
    return list(names) + [tag+a+'+'+b for tag in ('', '25:', '75:') for a, b in combinations(names, 2)]


def errors(bank, observed):
    """Calculate nine absolute errors per acquisition. The nominee is always last."""
    if (observed.shape != (len(observed), 3, 3) or not len(observed) or len(bank) < 2
            or not np.isfinite(observed).all()
            or any(not k or ':' in k or '+' in k or v.shape != observed.shape
                   or not np.isfinite(v).all() for k, v in bank.items())):
        raise ValueError('Require named complete viability forecasts and nine measurements')
    keys = list(bank)
    names = field(keys[:-1]) + [keys[-1]]
    loss = np.empty((len(names), len(observed), 9))
    for j, name in enumerate(names):
        if name in bank:
            forecast = bank[name]
        else:
            tag, pair = name.split(':') if ':' in name else ('50', name)
            a, b = pair.split('+')
            weight = int(tag)/100.
            forecast = bank[b] + weight*(bank[a]-bank[b])
        loss[j] = abs(forecast-observed).reshape(-1, 9)
    return names, loss.transpose(1, 2, 0)


def assignment(rows, observed, predicted, *, draws=32768, permutations=1000):
    """Assign the whole ordered grid to a line, keeping replicate medians together."""
    if (not len(rows) or observed.shape != (len(rows), 3, 3) or predicted.shape != observed.shape
            or not np.isfinite(observed).all() or not np.isfinite(predicted).all()
            or rows[['first', 'second', 'pair', 'line']].isna().any().any()
            or any('/'.join(sorted((a, b))) != pair for a, b, pair in
                   rows[['first', 'second', 'pair']].itertuples(index=False, name=None))):
        raise ValueError('Require complete pairs and aligned grids')
    grids = np.stack((observed, predicted), axis=1)
    reverse = (rows['first'] > rows['second']).to_numpy()
    grids[reverse] = grids[reverse].swapaxes(-2, -1)
    idx = pd.MultiIndex.from_frame(rows[['pair', 'line']])
    pooled = pd.DataFrame(grids.reshape(len(rows), 18), index=idx).groupby(level=[0, 1]).median()
    pooled = pooled.reset_index()
    pooled = pooled[pooled.groupby('pair').line.transform('size') > 1].reset_index(drop=True)
    if pooled.empty:
        raise ValueError('At least one pair must span two lines')
    rng = np.random.default_rng(20261217306)
    gain = np.empty(len(pooled))
    shuffled = np.zeros(permutations)
    correct, expected = [], []
    measured, forecasts = np.split(pooled.iloc[:, 2:].to_numpy(), 2, axis=1)
    for indices in pooled.groupby('pair').indices.values():
        loss = abs(measured[indices, None, :]-forecasts[None, indices, :]).mean(-1)
        gain[indices] = loss.mean(1)-loss.diagonal()
        correct.append(loss.diagonal().mean())
        expected.append(loss.mean())
        lines = np.arange(len(indices))
        order = rng.permuted(np.broadcast_to(lines, (permutations, len(lines))), axis=1)
        shuffled += loss[lines, order].mean(axis=1)
    score, baseline = float(np.mean(correct)), float(np.mean(expected))
    ties = np.count_nonzero(shuffled / len(correct) <= score + 1.e-12)
    return dict(pairs=len(correct), lines=int(pooled.line.nunique()), cells_and_pairs=len(pooled),
                correct=score, random_expected_error=baseline, gain=baseline-score,
                permutation_p=(1+int(ties))/(1+permutations), permutations=permutations,
                draws=draws, **_intervals(pooled, gain, draws))

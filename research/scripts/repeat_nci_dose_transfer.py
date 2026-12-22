"""Learn recurring cell–agent and pair effects on dose grids from other plates."""
import numpy as np
import pandas as pd

from scripts.repeat_nci_combination_neural import exchange_order


def independent(mono):
    a, b = mono[:, 0, :, None], mono[:, 1, None, :]
    lower = np.minimum(a, b)
    return np.where(lower < 0, lower, np.minimum(a, 100.)*np.minimum(b, 100.)/100.)


def exchange(names):
    """Transpose the pair surface when exchanging all agent-specific summaries."""
    order = exchange_order(names)
    for i, key in enumerate(names):
        if key.startswith('pair_delta_'):
            order[i] = names.index('pair_delta_'+key[-1]+key[-2])
    return order


def _estimate(group, folds, values, evidence, penalty):
    """Each training fold is evaluated from its complement. Queries use all training folds."""
    code, levels = group.factorize(sort=False)
    if code.min() < 0:
        raise ValueError('Missing historical grouping key')
    out = np.empty_like(values, dtype=float)
    mass = np.empty_like(evidence, dtype=float)
    for fold in np.unique(folds):
        take = folds == fold
        prior = (folds >= 0) & ~take
        def total(x):
            sums = np.bincount(code[prior], weights=x[prior], minlength=len(levels))
            return sums[code[take]]
        for j in range(values.shape[1]):
            mass[take, j] = total(evidence[:, j])
            out[take, j] = total(values[:, j]) / (mass[take, j]+penalty)
    return out, mass


def history(frame, mono, growth, folds):
    """Estimate departures from the measured single-agent expectation.

    Rows must be ordered as in the paired dose arrays. The last axis of each
    growth matrix belongs to the second agent. Negative-one denotes queries.
    """
    n = len(frame)
    if (mono.shape != (n,2,3) or growth.shape != (n,3,3) or folds.shape != (n,)
            or folds.dtype.kind != 'i' or np.any(folds < -1) or len(np.unique(folds[folds>=0])) < 2
            or not np.isfinite(mono).all() or not np.isfinite(growth[folds>=0]).all()):
        raise ValueError('Require complete historical dose surfaces and plate folds')
    delta = np.zeros_like(growth, dtype=float)
    keep = folds >= 0
    delta[keep] = (growth[keep] - independent(mono[keep])).clip(-50., 50.)
    reverse = frame['first'].to_numpy() > frame['second'].to_numpy()
    canonical = delta.copy()
    canonical[reverse] = delta[reverse].transpose(0,2,1)
    pair, _ = _estimate(pd.Index(frame.pair), folds, canonical.reshape(n,9), np.ones((n,9)), 3.)
    pair = pair.reshape(n,3,3)
    pair[reverse] = pair[reverse].transpose(0,2,1)
    fields = {f'pair_delta_{i}{j}':pair[:,i,j] for i in range(3) for j in range(3)}

    # For each exposure the partner's growth sets the coefficient in the
    # positive-growth product. A weakly informative partner contributes less.
    residual = np.concatenate((delta, delta.transpose(0,2,1)))
    partner = np.concatenate((mono[:,1],mono[:,0]))
    weight = (partner/100.).clip(.15, 1.)
    cross = (residual*weight[:,None,:]).sum(2)
    evidence = np.broadcast_to(np.sum(weight**2, axis=1, keepdims=True), cross.shape)
    keys = [np.tile(frame.line.to_numpy(),2), np.r_[frame['first'],frame['second']]]
    if 'dose_a' in frame and 'dose_b' in frame:
        keys.append(np.r_[frame.dose_a,frame.dose_b])
    for kind, group, penalty in [
            ('overall', keys, 12.), ('date', [*keys, np.tile(frame.date.to_numpy(),2)], 6.)]:
        fit, mass = _estimate(pd.MultiIndex.from_arrays(group), np.tile(folds,2), cross, evidence, penalty)
        for side, section in [('a',slice(n)),('b',slice(n,None))]:
            fields[f'{side}_{kind}_evidence'] = mass[section,0]
            for j in range(3):
                fields[f'{side}_{kind}_effect_{j}'] = fit[section,j]
    return pd.DataFrame(fields, index=frame.index)

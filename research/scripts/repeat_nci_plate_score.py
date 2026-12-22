"""Paired center-dose errors, crossed by pair, line and assay date."""
from itertools import combinations

import numpy as np
from scipy.stats import norm
from repeat_matrix_score import draw_scores, pair_weights


def expand(new):
    """Include all new pairs, reserving the equal neural mixture as the nominee."""
    if 'plate_mean' in new or any('+' in k or ':' in k for k in new):
        raise ValueError('Ambiguous method names')
    bank = dict(new)
    for a, b in combinations(new, 2):
        for prefix, w in (('', .5), ('25:', .25), ('75:', .75)):
            name = prefix+a+'+'+b
            if w == .5 and {a, b} == {'plate_direct', 'plate_adaptive'}:
                name = 'plate_mean'
            bank[name] = w*new[a] + (1.-w)*new[b]
    if 'plate_mean' not in bank:
        raise ValueError('Missing paired neural forecasts')
    return bank


def limits(values):
    q = np.quantile(values, [.003125, .0125, .025, .975, .9875, .996875])
    return dict(interval95=q[[2, 3]].tolist(), interval97_5=q[[1, 4]].tolist(),
                interval99_375=q[[0, 5]].tolist())


def compare(rows, bank, y, *, draws=32768, equal_wells=False, subsets=None,
            nominee='plate_mean', protocol=230):
    """Reuse an identical crossed draw for all fixed and reselected comparisons."""
    labels = list(bank)
    j = labels.index(nominee)
    errors = abs(np.column_stack(list(bank.values())) - y[:, None])
    if errors.shape != (len(rows), len(bank)) or not np.isfinite(errors).all():
        raise ValueError('Incomplete middle-dose forecasts or measurements')
    pairs = rows.pair.to_numpy()
    weights = pair_weights(pairs)
    values = errors
    if equal_wells:
        # Cancel the pair weights in the original sampler and carry the new denominator.
        values = np.column_stack((errors, np.ones(len(rows)))) / weights[:, None]
    point = np.average(errors, weights=None if equal_wells else weights, axis=0)
    sampled = draw_scores(values.astype('float32'), pairs, [rows.line.to_numpy(), rows.date.to_numpy()], draws)
    if equal_wells:
        sampled = sampled[:, :-1] / sampled[:, -1, None]
    if not len(sampled):
        raise ValueError('No valid crossed draws')
    alpha = .05 / (protocol*(protocol+1))

    def contrast(cols, candidate=j):
        best = cols[np.argmin(point[cols])]
        rival = sampled[:, cols].min(1) if len(cols)>1 else sampled[:, best]
        gains = rival - sampled[:, candidate]
        avg = point[best] - point[candidate]
        bounds = [point[i]-point[candidate]-norm.isf(alpha)*np.std(
            sampled[:, i]-sampled[:, candidate], ddof=1, dtype=float) for i in cols]
        return dict(nominee=labels[candidate], winner=labels[best], competitors=len(cols),
                    rank=1+int(np.sum(point[cols] < point[candidate])), loss=point[candidate],
                    rival_loss=point[best], gain=avg, percent=100*avg/point[best] if point[best] else None,
                    **limits(gains), percent_uncertainty=limits(100*gains/rival) if rival.min()>0 else None,
                    serial_normal_lower=min(bounds))

    others = [i for i in range(len(labels)) if i != j]
    selected = {}
    for key, (candidate, rivals) in (subsets or {}).items():
        if not rivals or candidate in rivals:
            raise ValueError('Invalid comparison')
        selected[key] = contrast([labels.index(k) for k in rivals], labels.index(candidate))
    return dict(rows=len(rows), pairs=len(set(pairs)), lines=rows.line.nunique(), dates=rows.date.nunique(),
                draws=len(sampled), attempted_draws=draws, equal_wells=equal_wells, alpha=alpha,
                field=contrast(others), fixed={labels[i]:contrast([i]) for i in others}, selected=selected)

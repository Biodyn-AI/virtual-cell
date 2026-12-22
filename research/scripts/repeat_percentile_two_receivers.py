"""One source-only transfer fit for a pair of earlier receiving cohorts."""
import numpy as np

from scripts.repeat_percentile_dpt import NAMES as ORIGINAL


NAMES = ORIGINAL + ['direct_marginal', 'direct_pair', 'neighbor_marginal',
                    'neighbor_shuffled', 'neighbor_conditional', 'neighbor_tree_shuffled',
                    'neighbor_tree']
PUBLIC = NAMES[34:40]+NAMES[44:54]+NAMES[61:63]+NAMES[68:70]+NAMES[75:77]


def fit(history, receiving):
    """Use only the four source cohorts and keep the resulting weights common to both sites."""
    if len(history) != 6 or len(receiving) != 2 or len(set(receiving)) != 2 or not set(receiving) <= history.keys():
        raise ValueError('Require two different receiving cohorts out of six')
    source = np.stack([g for k, g in history.items() if k not in receiving])
    if source.shape != (4, 6, 77, 77) or not np.isfinite(source).all():
        raise ValueError('Expected finite Gram matrices for all four sources')
    gram = source.mean(0)
    estimates = {}

    def add(key, use, marker=False, penalty=1.e-6):
        scores = gram if marker else gram.mean(0, keepdims=True)
        w = np.zeros((6, 77))
        for j, score in enumerate(scores):
            g = score[np.ix_(use, use)]+np.eye(len(use))*penalty
            direction = np.linalg.solve(g, np.ones(len(use)))
            w[j, use] = direction / direction.sum()
        if not marker:
            w[:] = w[0]
        estimates[key] = w

    for n in (20, 22):
        for penalty in (1.e-6, 1.e-4):
            for mode in ('shared', 'marker'):
                use = [NAMES.index(k) for k in PUBLIC[:n]]
                add(f'cal_{n}_{mode}_{penalty:.0e}', use, mode == 'marker', penalty)
    add('expanded', np.arange(68))
    add('replace', np.r_[:61, 63:70])
    for j in range(70, 75):
        add(NAMES[j]+'_fit', np.r_[:70, j])
    add('marker_70', np.arange(70), True)
    add('all_shared', np.arange(77))
    add('all_marker', np.arange(77), True)
    add('frozen', np.arange(70))
    return estimates


def paired_minimum(loss, counts):
    """Return each resample's minimum, skipping only provably dominated competitors."""
    if (loss.ndim != 2 or not loss.size or counts.ndim != 2 or counts.shape[1] != len(loss)
            or np.any(counts < 0) or not np.all(counts.sum(1) == len(loss))):
        raise ValueError('Require paired whole-participant bootstrap counts')
    # A forecast with no advantage for any person cannot improve a nonnegative
    # weighted mean over that rival. Retain the first copy of any exact tie.
    keep = np.ones(loss.shape[1], dtype=bool)
    for k in np.argsort(loss.mean(0), kind='stable')[:32]:
        if keep[k]:
            keep &= np.any(loss < loss[:, k, None], axis=0)
            keep[k] = True
    candidates = loss[:, keep]
    lowest = np.full(len(counts), np.inf)
    for start in range(0, candidates.shape[1], 128):
        scores = counts @ candidates[:, start:start+128]
        lowest = np.minimum(lowest, scores.min(1))
    return lowest/len(loss)

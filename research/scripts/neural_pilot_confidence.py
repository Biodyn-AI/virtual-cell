"""Check whether agreement between two neural RNA pilots predicts held retrieval."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from competitive_confidence import top_half
from neural_held_repeat import assess
from neural_pilot_retrieval import directions


def pilot_scores(profiles):
    if profiles.ndim != 3 or len(profiles) != 2 or profiles.shape[1] < 2:
        raise ValueError('Two pilot groups and multiple interventions are required')
    left, right = directions(profiles)
    cross = left @ right.T
    matched = np.diag(cross)
    # Symmetrizing treats either acquisition as a query against the opposite pilot.
    wrong = ((cross.sum(0) + cross.sum(1)) / 2 - matched) / (len(matched) - 1)
    return dict(margin=matched-wrong, matched=matched)


def null_allocations(n_targets):
    half = n_targets // 2
    if n_targets <= 20:
        return np.array(list(combinations(range(n_targets), half))), True
    rng = np.random.default_rng(515)
    # Independent random ranks give equiprobable subsets of exactly half the targets.
    return np.argpartition(rng.random((50000, n_targets)), half, axis=1)[:, :half], False


def compare_halves(values, selected, allocation=None, exact=True):
    selected = np.asarray(selected, bool)
    if not len(selected) or selected.sum() * 2 != len(selected) or len(values) != len(selected):
        raise ValueError('The selected and unselected groups must have the same size')
    if allocation is None:
        allocation, exact = null_allocations(len(values))
    upper = values[selected].mean()
    lower = values[~selected].mean()
    upper_null = values[np.asarray(allocation)].mean(1)
    count = np.count_nonzero(upper_null >= upper-1e-12)
    p = count/len(upper_null) if exact else (count+1)/(len(upper_null)+1)
    return dict(selected=float(upper), unselected=float(lower), difference=float(upper-lower),
                one_sided_p=float(p))


def evaluate(folder):
    with np.load(folder/'early.npz') as early, np.load(folder/'late.npz') as late, np.load(folder/'pilot-forecasts.npz') as bank:
        if not all(np.array_equal(early[k], z[k]) for k in ('genes', 'targets') for z in (late, bank)):
            raise ValueError('Pilot, held and forecast axes differ')
        targets = early['targets'].tolist()
        pilots = early['profiles'].astype(float)
        held = late['profiles'].astype(float)
        forecast = bank['predictions'][bank['methods'].tolist().index('cross_gene_modes')]

    return score_panel(targets, pilots, held, forecast)


def score_panel(targets, pilots, held, forecast):
    pre = pilot_scores(pilots)
    held_metrics = assess(held, np.broadcast_to(forecast, held.shape))
    outcomes = dict(identity=held_metrics['identity'].mean(0), retrieval=held_metrics['first_place'].mean(0),
                    mae_gain=np.abs(held).mean((0, 2))-held_metrics['mae'].mean(0))
    allocations, exact = null_allocations(len(targets))
    report = {}
    for name, scores in pre.items():
        chosen = top_half(dict(zip(targets, scores)))
        mask = np.isin(targets, chosen)
        report[name] = dict(selected=chosen, pilot_scores=dict(zip(targets, scores.tolist())),
                            outcomes={k: compare_halves(v, mask, allocations, exact) for k, v in outcomes.items()})
    return dict(targets=targets, rules=report, null_allocations=len(allocations), exact=exact)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.folder), indent=2, allow_nan=False)+'\n')

"""Score sealed predictions of future reporter readings in identically matched daughters."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def finite_spearman(first, second):
    if np.ptp(first) < 1e-12 or np.ptp(second) < 1e-12:
        return None
    return float(spearmanr(first, second).statistic)


def score_panel(names, forecasts, observed, current, rng, candidates=('shared_landmark', 'shared_change'),
                references=('persistence', 'current_ridge1', 'historical_median', 'source_selected')):
    complete = np.isfinite(observed).all(axis=1)
    if complete.sum() < 3:
        raise ValueError('Too few fully followed daughters')
    counts = np.isfinite(observed).sum(axis=0)
    all_available = np.nanmean(np.abs(forecasts - observed), axis=1)
    predictions, y, latest = forecasts[:, complete], observed[complete], current[complete, None]
    loss = np.abs(predictions - y)
    per_cell = loss.mean(axis=2)
    per_method = per_cell.mean(axis=1)
    boot = []
    for _ in range(20):
        weights = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=100) / len(y)
        boot.append(weights @ per_cell.T)
    boot = np.vstack(boot)
    methods = {}
    for i, method in enumerate(names):
        methods[method] = {'mae': per_method[i], 'complete_mae_by_age': loss[i].mean(axis=0).tolist(),
                           'available_mae_by_age': all_available[i].tolist(),
                           'change_spearman_by_age': [finite_spearman((predictions[i] - latest)[:, j],
                                                                     (y - latest)[:, j]) for j in range(3)]}
    contrasts = {}
    for candidate in candidates:
        i = names.index(candidate)
        baselines = [j for j, k in enumerate(names) if k not in candidates]
        strongest = min(baselines, key=lambda j: per_method[j])
        deltas = boot[:, baselines].min(axis=1) - boot[:, i]
        improvement = {}
        for competitor in references:
            j = names.index(competitor)
            improvement[competitor] = [float(per_method[j] - per_method[i]),
                                        np.quantile(boot[:, j] - boot[:, i], [0.025, 0.975]).tolist()]
        # Reassign only the modeled change while retaining the actual six-hour anchor.
        increments = predictions[i] - latest
        shuffled = [np.abs(latest + increments[rng.permutation(len(y))] - y).mean() for _ in range(500)]
        contrasts[candidate] = {
            'best_fixed_baseline': names[strongest],
            'best_baseline_minus_candidate': float(per_method[strongest] - per_method[i]),
            'reselected_baseline_ci95': np.quantile(deltas, [0.025, 0.975]).tolist(),
            'comparisons': improvement,
            'randomized_increment_mean_mae': float(np.mean(shuffled)),
            'rank_of_candidate': int(1 + np.sum(per_method < per_method[i] - 1e-12)),
        }
    return {'eligible': len(observed), 'complete': len(y), 'observed_by_age': counts.tolist(),
            'methods': methods, 'contrasts': contrasts}


def score(directory, output):
    seal = json.loads((directory / 'forecast_seal.json').read_text())
    panels = {}
    for panel in ('cornwell', 'mammary', 'retinal'):
        path = directory / f'{panel}_forecasts.npz'
        if hashlib.sha256(path.read_bytes()).hexdigest() != seal['forecasts_sha256'][path.name]:
            raise ValueError('Predictions changed after being frozen')
        with np.load(path) as sealed, np.load(directory / f'{panel}_outcomes.npz') as outcomes:
            names = list(sealed['methods'])
            if not all(np.array_equal(outcomes[k], sealed[k]) for k in ('ids', 'groups')):
                raise ValueError('Receiving cell identities differ')
            groups = outcomes['groups']
            for group in (np.unique(groups) if panel == 'cornwell' else [None]):
                selected = np.ones(len(groups), bool) if group is None else groups == group
                label = f'{panel}_{group}' if group is not None else panel
                panels[label] = score_panel(names, sealed['forecasts'][:, selected], outcomes['y'][selected],
                                            sealed['current'][selected], np.random.default_rng(8153))
    output.write_text(json.dumps({'seal': seal, 'panels': panels}, allow_nan=False, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    score(args.directory, args.output)

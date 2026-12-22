"""Compare the final H1 population forecast with both published-reference profiles on matched targets."""

import argparse
from pathlib import Path

import numpy as np
from competitive_crispri import dump, load


def compare(results):
    population = load(results / 'competitive_population_joint_test.json.gz')
    scored = load(results / 'competitive_luan_des_verified.json.gz')
    bulk = load(results / 'competitive_luan_scores.json.gz')
    if population['targets'] != scored['targets'] or scored['targets'] != bulk['targets']:
        raise ValueError('All perturbations must be paired in the same order')
    anchors = scored['anchors']

    def combined(des, pds, mae):
        terms = [
            (des - anchors['des']) / (1 - anchors['des']),
            (pds - anchors['pds']) / (1 - anchors['pds']),
            (anchors['mae'] - mae) / anchors['mae'],
        ]
        return np.maximum(0.0, terms).mean(axis=0)

    current = {k: np.array(v) for k, v in population['per_target']['signed25_empirical'].items()}
    size = len(population['targets'])
    n_draws = 200000

    def score(metrics, draws=None):
        parts = {k: (v[draws].mean(axis=1) if draws is not None else v.mean()) for k, v in metrics.items()}
        return combined(**parts)

    if not np.isclose(
        score(current), population['summary']['signed25_empirical']['aggregate'], atol=1e-12, rtol=0
    ):
        raise ValueError('Population aggregate differs from the official code')
    gain = {}
    for name in ('liu_six_calibrated_selected_gain', 'liu_six_calibrated_unit_gain', 'Luan_V5'):
        abundance = bulk['metrics'][name if name == 'Luan_V5' else name + '_nonnegative']
        model = scored['methods'][name]
        metrics = {k: np.array(abundance[k]) for k in ('pds', 'mae')}
        metrics['des'] = np.array(model['per_target_des'])
        if not np.isclose(score(metrics), model['summary']['historical_anchor_score'], atol=1e-12, rtol=0):
            raise ValueError('Reference aggregate differs from historical score')
        # The upper endpoint for Luan is close to zero. More draws reduce Monte Carlo error.
        rng = np.random.default_rng(11919)
        differences = []
        for start in range(0, n_draws, 5000):
            draws = rng.integers(size, size=(min(5000, n_draws-start), size))
            differences.append(score(current, draws)-score(metrics, draws))
        diff = np.concatenate(differences)
        gain[name] = dict(
            aggregate_gain=float(score(current) - score(metrics)),
            paired_interval=np.quantile(diff, [0.025, 0.975]).tolist(),
        )
    dump(
        results / 'competitive_h1_matched_scores.json.gz',
        dict(n=size, compared=gain, bootstrap_draws=n_draws),
    )
    print(gain, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('results', type=Path)
    compare(cli.parse_args().results)

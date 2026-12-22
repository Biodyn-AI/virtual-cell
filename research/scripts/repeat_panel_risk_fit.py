"""Evaluate cross-fitted reference diagnostics with one of four laboratories omitted."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from scripts import repeat_adaptive_panel as adaptive
from scripts import repeat_panel_risk as risk
from scripts.repeat_panel_history import history, scores
from scripts.repeat_panel_holdout import digest
from scripts.repeat_sparse_issue import load_state
from scripts.repeat_sparse_score import extend
from scripts.repeat_surface_confirmation import ordered_loss
from scripts.repeat_surface_score import envelope

INDIVIDUALS = [*adaptive.EXPERTS, *risk.ARMS]


def apply(z, bank, y, params):
    forecasts = [adaptive.combine(z[..., risk.columns(k, z)], bank, params[k]) for k in risk.ARMS]
    cdf = np.concatenate((bank, forecasts))
    per_marker = []
    for j in range(6):
        methods, loss = extend(INDIVIDUALS, ordered_loss(cdf[:, :, j:j+1], y[:, j:j+1]))
        per_marker.append(loss)
    methods[-1] = 'risk'
    return cdf, methods, np.stack(per_marker, axis=1)


def assess(row, donors, names, estimates, draws=16384):
    if donors != row['donors'] or estimates.shape != (len(donors), len(names)) or names[-1] != 'risk':
        raise ValueError('Different scoring order or historical participants')
    old = ['prior:' + k for k in row['methods']]

    def compare(other, labels):
        return envelope(np.column_stack((other, estimates[:, -1])), [*labels, 'risk'],
                        len(labels), draws, seed=219, two_sites=True)

    all_rivals = np.column_stack((row['scores'], estimates[:, :-1]))
    report = dict(field=compare(all_rivals, old + names[:-1]), previous=compare(row['scores'], old))
    for k in risk.ARMS[:-1]:
        report[k] = compare(estimates[:, [names.index(k)]], [k])
    return report


def previous():
    """Include the two mixtures for 213 and all the prospectively issued 217 entries for 214."""
    early = scores('sparse')['sites']
    late = scores('pooled')['sites']

    def supplemental(prefix, suffix):
        path = Path(f'results/repeat_{prefix}_{suffix}.json.gz')
        release = json.loads(Path(f'results/repeat_{prefix}_recovery.json').read_bytes())
        if digest(path) != release['outputs_sha256'][str(path)]:
            raise ValueError('Different supplementary scores')
        with gzip.open(path) as stream:
            return json.load(stream)

    mixtures = supplemental('sparse', 'mixtures')
    extra = supplemental('adaptive', 'scores')
    for site, row in early.items():
        row['methods'].extend(['mean', 'minimax'])
        row['scores'] = np.column_stack((row['scores'], mixtures['sites'][site]['mixtures']))
        if len(row['methods']) != 5554:
            raise ValueError('Incomplete study 213 field')
    for site, row in late.items():
        extended = extra['sites'][site]
        if (extended['donors'] != row['donors'] or len(extended['methods']) != 7322
                or extended['methods'][:len(row['methods'])] != row['methods']):
            raise ValueError('Incomplete study 214 field')
        np.testing.assert_allclose(np.asarray(extended['scores'])[:, :len(row['methods'])],
                                   row['scores'], rtol=0., atol=2e-14)
    return {**early, **extra['sites']}


def run(sparse, pooled, directory):
    prior = previous()
    directory.mkdir(exist_ok=True, parents=True)
    state, spec = load_state(sparse / 'weights', benchmarks=False)
    students = list(state[1].values())
    z, gram, labels, tokens = [], [], [], []
    for site, key, sample, experts, y in history(sparse, pooled):
        features, bank = risk.inputs(sample, experts, students)
        z.append(features)
        gram.append(adaptive.moments(bank, y))
        labels.append(site)
        tokens.append(key)
        # Reuse the checked forecasts after fitting, without holding all 84 banks in RAM.
        np.savez(directory / (key + '_inputs.npz'), bank=bank, y=y, ids=sample['ids'])
        print(site, key, 'features', flush=True)
    z, gram, labels = map(np.asarray, (z, gram, labels))
    report = dict(students=spec['hashes'], individuals=INDIVIDUALS, sites={})
    for site, old in prior.items():
        params = risk.train(z, gram, labels, site)
        row = dict(donors=[], fit=params, marker_losses=[], forecasts={})
        for i in np.flatnonzero(labels == site):
            key = tokens[i]
            with np.load(directory / (key + '_inputs.npz')) as src:
                cdf, methods, loss = apply(z[i], src['bank'], src['y'], params)
                destination = directory / (key + '.npz')
                np.savez_compressed(destination, ids=src['ids'], cdf=cdf)
            if report.setdefault('methods', methods) != methods:
                raise ValueError('Different method order')
            row['forecasts'][key] = digest(destination)
            row['donors'].append(key)
            row['marker_losses'].append(loss.tolist())
        estimates = np.asarray(row['marker_losses']).mean(2)
        row['scores'] = estimates.tolist()
        row['contrasts'] = assess(old, row['donors'], methods, estimates)
        report['sites'][site] = row
        print(site, {k: round(v['percent'], 4) for k, v in row['contrasts'].items()}, flush=True)
    report['deploy'] = risk.train(z, gram, labels)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('sparse', 'pooled', 'directory', 'output'):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.output.exists() or args.directory.exists():
        raise FileExistsError('Run in an empty destination')
    report = run(args.sparse, args.pooled, args.directory)
    with args.output.open('xb') as stream:
        stream.write(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))

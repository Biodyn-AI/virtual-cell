"""Learn separate CDF weights and omit each historical cohort from its own fit."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import repeat_split_panel as model
from scripts.repeat_joint_evaluate import errors, report_file
from scripts.repeat_panel_holdout import digest
from scripts.repeat_sparse_score import extend
from scripts.repeat_split_experts import EXPERTS, SIZES
from scripts.repeat_surface_confirmation import ordered_loss
from scripts.repeat_surface_score import envelope

ARMS = ('fixed', 'fixed_split', 'shared', 'split')
NAMES = [*EXPERTS, *ARMS]


def train(z, grams, sites, omit=None):
    if omit is not None and omit not in sites:
        raise ValueError('Unknown omitted cohort')
    active = np.ones(len(sites), dtype=bool) if omit is None else sites != omit
    _, groups, sizes = np.unique(sites[active], return_inverse=True, return_counts=True)
    return model.train(z[active], grams[active], 1. / (sizes[groups] * len(sizes)))


def expanded(cdf, y):
    names, losses = extend(NAMES, ordered_loss(cdf, y))
    names[-1] = 'split'
    return names, losses


def read(folder, manifest, token):
    path = folder / 'cache' / (token + '.npz')
    if digest(path) != manifest['packets'][token]:
        raise ValueError('Changed expert bank')
    with np.load(path) as bank:
        return bank['cdf'], bank['target'], {k: bank[k] for k in ('x', 'y', 'query')}


def assess(names, scores, donors, earlier=None):
    def compare(field, labels):
        return envelope(field, labels, len(labels) - 1, 16384, seed=219, two_sites=True)

    stats = {'field': compare(scores, names)}
    for key in ARMS[:-1]:
        stats[key] = compare(scores[:, [names.index(key), -1]], [key, 'split'])
    if earlier is not None:
        if earlier['donors'] != donors:
            raise ValueError('Inconsistent comparison participants')
        # Preserve the old labels separately, including forecasts shared with this comparison.
        prior = ['old:' + key for key in earlier['methods']]
        stats['expanded'] = compare(np.column_stack((earlier['scores'], scores)), prior + names)
    return stats


def run(folder):
    cache = folder / 'cache.json'
    manifest = json.loads(cache.read_bytes())
    short, short_hash = report_file('short_scores', 'short')
    donors = manifest['donors']
    if (manifest['methods'] != list(EXPERTS) or short_hash != manifest['short']
            or {k: len(v) for k, v in donors.items()} != SIZES
            or len(set(k for group in donors.values() for k in group)) != sum(SIZES.values())):
        raise ValueError('Wrong methods or historical samples')
    rows = [(site, token) for site, keys in donors.items() for token in keys]
    sites = np.array([s for s, _ in rows])
    z, grams = [], []
    for _, token in rows:
        cdf, target, sample = read(folder, manifest, token)
        z.append(model.features(**sample, cdf=cdf))
        grams.append(model.moments(cdf, target))
    z, grams = np.stack(z), np.stack(grams)
    print('Verified all historical inputs', flush=True)
    spec = dict(methods=list(EXPERTS), hashes=manifest['hashes'], cache=digest(cache),
                fits=train(z, grams, sites), omitted={})
    report = dict(sites={}, individuals=NAMES)
    for site, keys in donors.items():
        fit = train(z, grams, sites, omit=site)
        spec['omitted'][site] = fit
        table, markers = [], []
        for token in keys:
            cdf, target, sample = read(folder, manifest, token)
            extra = model.predict(sample, dict(zip(EXPERTS, cdf, strict=True)),
                                  dict(methods=spec['methods'], fits=fit))
            if tuple(extra) != ARMS:
                raise ValueError('Changed control order')
            forecasts = np.concatenate([cdf, np.stack(list(extra.values()))])
            names, losses = expanded(forecasts, target)
            if report.setdefault('methods', names) != names:
                raise ValueError('Changed competitor order')
            marker = errors(forecasts, target)
            np.testing.assert_allclose(marker.mean(1), losses[[names.index(k) for k in NAMES]], atol=2e-12, rtol=0.)
            markers.append(marker.tolist())
            table.append(losses)
        scores = np.stack(table)
        contrasts = assess(names, scores, keys, short['sites'].get(site))
        report['sites'][site] = dict(donors=keys, scores=scores.tolist(),
                                     marker_losses=markers, contrasts=contrasts)
        print(site, {k: round(v['percent'], 4) for k, v in contrasts.items()}, flush=True)
    return spec, report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('coefficients', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    spec, report = run(args.folder)
    with args.coefficients.open('x') as out:
        json.dump(spec, out, indent=2, allow_nan=False)
        out.write('\n')
    report['spec'] = digest(args.coefficients)
    with args.output.open('xb') as out:
        out.write(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))

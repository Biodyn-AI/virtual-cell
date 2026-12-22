"""Compare four-fold local weighting to fixed mixtures on released 128-reference studies."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from scripts import repeat_channel_evaluate as channel
from scripts import repeat_panel_validation as validation
from scripts.repeat_adaptive_panel import EXPERTS
from scripts.repeat_joint_evaluate import report_file
from scripts.repeat_panel_history import history
from scripts.repeat_panel_holdout import digest
from scripts.repeat_panel_risk_fit import previous
from scripts.repeat_sparse_issue import load_state, personalized
from scripts.repeat_sparse_score import extend
from scripts.repeat_surface_confirmation import ordered_loss
from scripts.repeat_surface_score import envelope

INDIVIDUALS = [*EXPERTS, 'continued_refit', 'pooled', 'combined', 'channel', 'channel_conditional',
               *validation.RULES]


def local_folds(folder, key, sample, sha):
    source = folder / 'paired' / (key + '.npz')
    if digest(source) != sha:
        raise ValueError('Different validation source')
    with np.load(source) as ref, np.load(folder / 'local' / source.name) as pred:
        if (set(ref.files) != {'x', 'y', 'reference_ids'} or pred['source'].item() != sha
                or not np.array_equal(pred['ids'], sample['reference_ids'])
                or any(not np.array_equal(ref[k], sample[k]) for k in ref.files)):
            raise ValueError('Mismatched paired rows')
        return pred['cdf']


def measure(cdf, y):
    raw = np.stack([ordered_loss(cdf[:, :, j:j+1], y[:, j:j+1]) for j in range(6)])
    methods, by_marker = extend(INDIVIDUALS, raw)
    methods[-1] = 'conditional'
    return methods, by_marker.T


def assess(prior, names, row, draws=16384):
    labels, arrays = [], []
    for tag, methods, earlier in prior:
        if earlier['donors'] != row['donors']:
            raise ValueError('Historical participants changed')
        labels.extend(tag + ':' + name for name in methods)
        arrays.append(earlier['scores'])
    new = np.asarray(row['scores'])

    def compare(other, competitors):
        return envelope(np.column_stack((other, new[:, -1])), [*competitors, 'conditional'],
                        len(competitors), draws, seed=219, two_sites=True)

    result = dict(field=compare(np.column_stack([*arrays, new[:, :-1]]), labels + names[:-1]),
                  previous=compare(np.column_stack(arrays), labels))
    for k in [*INDIVIDUALS[:-1], '25:kumo+continued_refit']:
        result['quarter' if k.startswith('25:') else k] = compare(new[:, [names.index(k)]], [k])
    return result


def predict(sample, experts, local, state, models):
    original, _ = state
    students = list(original[0][1].values())
    historical = personalized(state, sample, protocol=214)
    x, y, query = sample['x'], sample['y'], sample['query']
    channel_field = channel.predict(models, sample, experts)
    field = dict(experts)
    for k in ('continued_refit', 'pooled'):
        field[k] = historical[k]
    for k in ('combined', 'channel'):
        field[k] = channel_field[k]
    # The student approximation omits the fitted correction and compact networks.
    held = validation.student_folds(students, x, y)
    weights = validation.weights(x, y, query, held, local)
    for k, w in weights.items():
        field[k] = validation.blend(field['continued_refit'], field['kumo'], w)
    # This additional comparator can use the same four networks for tuning and deployment.
    shifted = validation.student_folds([net.base for net in models.values()], x, y)
    other = validation.weights(x, y, query, shifted, local)['conditional']
    field['channel_conditional'] = validation.blend(field['combined'], field['kumo'], other)
    return np.stack([field[k] for k in INDIVIDUALS]), held, shifted, {**weights, 'channel_conditional': other}


def run(folder, sparse, pooled, trained):
    prior = previous()
    risk, risk_sha = report_file('panel_risk', 'panel_risk')
    earlier, channel_sha = report_file('channel_transfer', 'channel')
    models, hashes = channel.load(trained)
    if hashes != earlier['hashes']:
        raise ValueError('Changed channel weights')
    state = load_state(pooled / 'weights', protocol=214)
    directory = folder / 'forecasts'
    directory.mkdir()
    roster = json.loads((folder / 'roster.json').read_bytes())
    if set(roster) != {p.name for p in (folder / 'local').glob('*.npz')} or len(roster) != 84:
        raise ValueError('Incomplete local reference predictions')
    report = dict(individuals=INDIVIDUALS, forecasts={}, panel_risk=risk_sha, channel=channel_sha,
                  hashes=hashes, prior_weights=state[1]['hashes'], sites={})
    for site, key, sample, experts, y in history(sparse, pooled):
        local = local_folds(folder, key, sample, roster[key + '.npz'])
        cdf, held, shifted, weights = predict(sample, experts, local, state, models)
        names, marker = measure(cdf, y)
        if report.setdefault('methods', names) != names or key in report['forecasts']:
            raise ValueError('Changed method ordering or repeated token')
        row = report['sites'].setdefault(site, dict(donors=[], scores=[], marker_losses=[], weights=[]))
        j = len(row['donors'])
        scores = marker.mean(1)
        for label in [*EXPERTS, 'combined', 'channel']:
            old = earlier['sites'][site]['scores'][j][earlier['methods'].index(label)]
            np.testing.assert_allclose(scores[names.index(label)], old, rtol=0., atol=2e-12)
        if site in ('Miami', 'Melbourne'):
            for label in ('continued_refit', 'pooled'):
                old = prior[site]['scores'][j][prior[site]['methods'].index(label)]
                np.testing.assert_allclose(scores[names.index(label)], old, rtol=0., atol=2e-12)
        path = directory / (key + '.npz')
        np.savez_compressed(path, cdf=cdf, ids=sample['ids'], held=held, shifted=shifted, **weights)
        report['forecasts'][key] = digest(path)
        row['donors'].append(key)
        row['marker_losses'].append(marker.tolist())
        row['scores'].append(scores.tolist())
        row['weights'].append({k: w.mean(0).tolist() for k, w in weights.items()})
        print(site, j+1, flush=True)
    for site, old in prior.items():
        row = report['sites'][site]
        banks = [('prior', old['methods'], old), ('risk', risk['methods'], risk['sites'][site]),
                 ('channel', earlier['methods'], earlier['sites'][site])]
        row['contrasts'] = assess(banks, names, row)
        print(site, {k: round(v['percent'], 4) for k, v in row['contrasts'].items()}, flush=True)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('folder', 'sparse', 'pooled', 'trained', 'output'):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.output.exists():
        raise FileExistsError(args.output)
    report = run(args.folder, args.sparse, args.pooled, args.trained)
    with args.output.open('xb') as stream:
        stream.write(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))

"""Replay channel-shift training on the four released 128-reference cohorts."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_adaptive_panel import EXPERTS
from scripts.repeat_joint_evaluate import report_file
from scripts.repeat_panel_history import history
from scripts.repeat_panel_holdout import digest
from scripts.repeat_panel_risk_fit import previous
from scripts.repeat_sparse_evaluate import MODES, arrays
from scripts.repeat_sparse_score import TARGETS, extend
from scripts.repeat_surface_confirmation import ordered_loss
from scripts.repeat_surface_score import GRID, envelope

ARMS = ('base', 'shift')
NETS = tuple(mode + '_' + arm for arm in ARMS for mode in MODES)
INDIVIDUALS = [*EXPERTS, *NETS, 'base', 'shift', 'combined', 'channel']
SIZES = {'Stanford': 19, 'Berlin': 17, 'Miami': 18, 'Melbourne': 30}


def load(folder):
    from scripts.repeat_channel_learning import network

    models, hashes = {}, {}
    for mode in MODES:
        path = folder / (mode + '_channel.pt')
        hashes[path.name] = digest(path)
        if path.with_suffix('.sha256').read_text().split() != [hashes[path.name], path.name]:
            raise ValueError('Different channel checkpoint')
        states = torch.load(path, weights_only=True, map_location='cpu')
        if set(states) != set(ARMS):
            raise ValueError('Unexpected channel arms')
        for arm in ARMS:
            model = network()
            model.load_state_dict(states[arm])
            models[mode + '_' + arm] = model.eval()
    return models, hashes


@torch.inference_mode()
def predict(models, sample, experts):
    if (set(sample) - {'x', 'y', 'query', 'ids', 'reference_ids'} or len(sample['query']) != 768
            or set(experts) != set(EXPERTS)):
        raise ValueError('Expected only the 128 paired cells, 768 visible query rows and five experts')
    ref, query = arrays(sample, references=128)
    field = {key: experts[key] for key in EXPERTS}
    field.update({key: models[key](ref, query)[0].numpy() for key in NETS})
    for arm in ARMS:
        field[arm] = (field['stable_' + arm] + field['spectrum_' + arm]) / 2
    field['combined'] = (field['base'] + field['shift']) / 2
    field['channel'] = .50 * field['shift'] + .30 * field['base'] + .20 * field['kumo']
    return field


def score(cdf, y):
    if (cdf.shape != (13, len(y), 6, 64) or y.shape != (len(y), 6)
            or not (0 <= cdf.min() <= cdf.max() <= 1 and np.diff(cdf).min() >= -1e-5)):
        raise ValueError('Different panel or invalid forecast')
    # Interpolate pair losses for each marker, without forming 198 more forecast arrays.
    raw = np.stack([ordered_loss(cdf[:, :, j:j+1], y[:, j:j+1]) for j in range(6)])
    names, marker = extend(INDIVIDUALS, raw)
    names[-1] = 'channel'
    return names, marker.mean(0), marker.T


def assess(site, donors, old, risk, names, scores, draws=16384):
    archived = risk['sites'][site]
    count = 5554 if site in ('Stanford', 'Berlin') else 7322
    if (not donors == old['donors'] == archived['donors'] or len(old['methods']) != count
            or len(risk['methods']) != 146 or len(names) != 211 or names[-1] != 'channel'):
        raise ValueError('Different historical participants or comparison counts')
    labels = ['prior:' + k for k in old['methods']] + ['risk:' + k for k in risk['methods']]
    prior = np.column_stack((old['scores'], archived['scores']))
    field = np.column_stack((prior, scores))
    if (field.shape != (len(donors), count + 146 + 211) or len(set(labels + names)) != field.shape[1]
            or not np.isfinite(field).all() or field.min() < 0):
        raise ValueError('Invalid comparison field')
    # The five historical experts should be identical in all three score tables.
    for key in EXPERTS:
        for prefix in ('prior:', 'risk:'):
            np.testing.assert_allclose(prior[:, labels.index(prefix + key)], scores[:, names.index(key)],
                                       rtol=0., atol=2.e-12)

    def compare(matrix, methods):
        return envelope(matrix, methods, len(methods) - 1, draws, seed=219, two_sites=True)

    contrasts = dict(field=compare(field, labels + names),
                     previous=compare(np.column_stack((prior, scores[:, -1])), labels + ['channel']))
    for key in INDIVIDUALS[:-1]:
        contrasts[key] = compare(scores[:, [names.index(key), -1]], [key, 'channel'])
    for prefix in ('', 'stable_', 'spectrum_'):
        arms = [prefix + k for k in ARMS]
        contrasts[prefix + 'paired'] = compare(scores[:, [names.index(k) for k in arms]], arms)
    return contrasts


def save(path, cdf, ids):
    """Keep row-level forecasts for replay. A restart must reproduce the same arrays."""
    if path.exists():
        with np.load(path) as old:
            if (set(old.files) != {'cdf', 'ids'} or not np.array_equal(old['ids'], ids)
                    or not np.array_equal(old['cdf'], cdf)):
                raise ValueError('Different previous forecast')
    else:
        with path.with_suffix('.partial').open('wb') as stream:
            np.savez_compressed(stream, ids=ids, cdf=cdf)
        path.with_suffix('.partial').replace(path)
    return digest(path)


def run(folder, sparse, pooled):
    models, hashes = load(folder)
    prior = previous()
    risk, risk_sha = report_file('panel_risk', 'panel_risk')
    if {k: len(v['donors']) for k, v in prior.items()} != SIZES or risk['sites'].keys() != prior.keys():
        raise ValueError('Changed historical cohorts')
    directory = folder / 'forecasts'
    directory.mkdir(exist_ok=True)
    report = dict(individuals=INDIVIDUALS, nominee='channel', hashes=hashes, forecasts={},
                  panel_risk=risk_sha, markers=list(TARGETS), grid=GRID.tolist(), sites={})
    for site, key, sample, experts, y in history(sparse, pooled):
        cdf = np.stack(list(predict(models, sample, experts).values()))
        names, losses, marker = score(cdf, y)
        if report.setdefault('methods', names) != names or key in report['forecasts']:
            raise ValueError('Changed comparison order or repeated participant')
        report['forecasts'][key] = save(directory / (key + '.npz'), cdf, sample['ids'])
        row = report['sites'].setdefault(site, dict(donors=[], scores=[], marker_losses=[]))
        row['donors'].append(key)
        row['scores'].append(losses.tolist())
        row['marker_losses'].append(marker.tolist())
        print(site, len(row['donors']), flush=True)
    if {p.stem for p in directory.glob('*.npz')} != report['forecasts'].keys():
        raise ValueError('Unexpected forecast inventory')
    for site, old in prior.items():
        row = report['sites'][site]
        row['contrasts'] = assess(site, row['donors'], old, risk, report['methods'], np.asarray(row['scores']))
        print(site, {k: round(v['percent'], 4) for k, v in row['contrasts'].items()}, flush=True)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('folder', 'sparse', 'pooled', 'output'):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    report = run(args.folder, args.sparse, args.pooled)
    with args.output.open('xb') as stream:
        stream.write(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))

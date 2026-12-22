"""Compare local and global estimates on the released 16-reference panels."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_joint_evaluate import errors, released, report_file
from scripts.repeat_panel_holdout import digest
from scripts.repeat_sparse_evaluate import MODES, arrays
from scripts.repeat_sparse_score import extend
from scripts.repeat_surface_confirmation import ordered_loss
from scripts.repeat_surface_score import envelope

ARMS = ('global', 'local')
NETS = tuple(mode + '_' + arm for arm in ARMS for mode in MODES)
INDIVIDUALS = [*NETS, 'global', 'half', 'local']
DUPLICATE = 'stable_local+spectrum_local'


def load(folder):
    from scripts.repeat_neighbor_learning import network

    models, hashes = {}, {}
    for mode in MODES:
        path = folder / (mode + '_neighbor.pt')
        hashes[path.name] = digest(path)
        if path.with_suffix('.sha256').read_text().split() != [hashes[path.name], path.name]:
            raise ValueError('Different neighbor checkpoint')
        states = torch.load(path, weights_only=True, map_location='cpu')
        if set(states) != set(ARMS):
            raise ValueError('Unexpected neighbor arms')
        for arm in ARMS:
            model = network(local=arm == 'local')
            model.load_state_dict(states[arm])
            models[mode + '_' + arm] = model.eval()
    return models, hashes


@torch.inference_mode()
def predict(models, sample):
    if set(sample) - {'x', 'y', 'query', 'ids', 'reference_ids'} or len(sample['query']) != 768:
        raise ValueError('Expected only the 16 paired cells and 768 visible query rows')
    ref, query = arrays(sample, references=16)
    field = {key: models[key](ref, query)[0].numpy() for key in NETS}
    for arm in ARMS:
        field[arm] = (field['stable_' + arm] + field['spectrum_' + arm]) / 2
    field['half'] = (field['global'] + field['local']) / 2
    return {key: field[key] for key in INDIVIDUALS}


def save(path, cdf, ids):
    """Keep row-level forecasts for replay. A restart must reproduce the same arrays."""
    if cdf.shape != (7, 768, 6, 64) or len(ids) != 768:
        raise ValueError('Unexpected forecast dimensions')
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


def score(cdf, y):
    marker = errors(cdf, y)
    names, losses = extend(INDIVIDUALS, ordered_loss(cdf, y))
    names[-1] = 'local'
    np.testing.assert_allclose(marker.mean(1), losses[[names.index(k) for k in INDIVIDUALS]],
                               atol=2e-12, rtol=0.)
    return names, losses, marker


def assess(site, donors, old, split, capture, names, scores, draws=16384):
    separate, trained = split['sites'][site], capture['sites'][site]
    if not donors == old['donors'] == separate['donors'] == trained['donors']:
        raise ValueError('Changed historical participant order')
    previous = (['old:' + k for k in old['methods']] + ['split:' + k for k in split['methods']]
                + ['capture:' + k for k in capture['methods']])
    labels = previous + names
    historical = np.column_stack((old['scores'], separate['scores'], trained['scores']))
    field = np.column_stack((historical, scores))
    if (len(old['methods']) != 8401 or len(split['methods']) != 288 or len(capture['methods']) != 52
            or len(names) != 52 or names[-1] != 'local' or len(set(labels)) != 8793
            or field.shape != (len(donors), len(labels)) or not np.isfinite(field).all() or field.min() < 0):
        raise ValueError('Inconsistent comparison field')

    def compare(matrix, methods):
        return envelope(matrix, methods, len(methods) - 1, draws, seed=219, two_sites=True)

    # The midpoint computed from losses differs from the float32 average only by rounding.
    np.testing.assert_allclose(scores[:, names.index(DUPLICATE)], scores[:, -1], atol=1e-7, rtol=0.)
    distinct = [j for j, k in enumerate(labels) if k != DUPLICATE]
    contrasts = dict(inclusive=compare(field, labels),
                     distinct=compare(field[:, distinct], [labels[j] for j in distinct]),
                     previous=compare(np.column_stack((historical, scores[:, -1])), previous + ['local']))
    contrasts['stress'] = compare(field[:, [labels.index('capture:stress'), -1]], ['stress', 'local'])
    for key in INDIVIDUALS[:-1]:
        contrasts[key] = compare(scores[:, [names.index(key), -1]], [key, 'local'])
    for mode in MODES:
        keys = [mode + '_' + arm for arm in ARMS]
        contrasts[mode + '_paired'] = compare(scores[:, [names.index(k) for k in keys]], keys)
    return contrasts


def run(folder, short):
    models, hashes = load(folder)
    earlier, prior_sha = report_file('short_scores', 'short')
    split, split_sha = report_file('split_transfer', 'split')
    capture, capture_sha = report_file('capture_transfer', 'capture')
    sites = earlier['sites']
    if (earlier['protocol'] != 215 or earlier['reference_cells'] != 16
            or capture['short'] != prior_sha or capture['split'] != split_sha
            or {k: len(v['donors']) for k, v in sites.items()} != {'Stanford': 19, 'Berlin': 17}):
        raise ValueError('Unexpected historical cohort or release')
    directory = folder / 'forecasts'
    directory.mkdir(exist_ok=True)
    report = dict(individuals=INDIVIDUALS, nominee='local', duplicate=DUPLICATE,
                  hashes=hashes, forecasts={}, short=prior_sha, split=split_sha, capture=capture_sha,
                  markers=earlier['markers'], grid=earlier['grid'], sites={})
    for site, key, sample, y in released(short, earlier, prior_sha):
        cdf = np.stack(list(predict(models, sample).values()))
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
    for site, old in sites.items():
        row = report['sites'][site]
        row['contrasts'] = assess(site, row['donors'], old, split, capture, report['methods'], np.asarray(row['scores']))
        print(site, {k: round(v['percent'], 4) for k, v in row['contrasts'].items()}, flush=True)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('short', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    report = run(args.folder, args.short)
    with args.output.open('xb') as stream:
        stream.write(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))

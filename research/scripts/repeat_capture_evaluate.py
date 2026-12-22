"""Compare stress training with mild training on the released 16-reference panels."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_joint_evaluate import errors, released, report_file
from scripts.repeat_sparse_evaluate import MODES, arrays
from scripts.repeat_sparse_score import extend
from scripts.repeat_surface_confirmation import ordered_loss
from scripts.repeat_surface_score import envelope

ARMS = ('mild', 'stress')
NETS = tuple(mode + '_' + arm for arm in ARMS for mode in MODES)
INDIVIDUALS = [*NETS, 'mild', 'half', 'stress']


def load(folder):
    from scripts.repeat_capture_learning import network

    models, hashes = {}, {}
    for mode in MODES:
        path = folder / (mode + '_capture.pt')
        digest = sha256(path.read_bytes()).hexdigest()
        if path.with_suffix('.sha256').read_text().split() != [digest, path.name]:
            raise ValueError('Different capture checkpoint')
        hashes[path.name] = digest
        states = torch.load(path, weights_only=True, map_location='cpu')
        if set(states) != set(ARMS):
            raise ValueError('Unexpected capture arms')
        for arm in ARMS:
            model = network()
            model.load_state_dict(states[arm])
            models[mode + '_' + arm] = model.eval()
    return models, hashes


@torch.inference_mode()
def predict(models, sample):
    if set(sample) - {'x', 'y', 'query', 'ids', 'reference_ids'} or len(sample['query']) != 768:
        raise ValueError('Expected only the 16 paired cells and 768 visible query rows')
    ref, query = arrays(sample, references=16)
    field = {key: models[key](ref, query)[0].numpy() for key in NETS}
    mild = (field['stable_mild'] + field['spectrum_mild']) / 2
    stress = (field['stable_stress'] + field['spectrum_stress']) / 2
    return dict(**field, mild=mild, half=(mild + stress) / 2, stress=stress)


def score(cdf, y):
    names, losses = extend(INDIVIDUALS, ordered_loss(cdf, y))
    names[-1] = 'stress'
    marker = errors(cdf, y)
    np.testing.assert_allclose(marker.mean(1), losses[[names.index(k) for k in INDIVIDUALS]],
                               atol=2e-12, rtol=0.)
    return names, losses, marker


def assess(site, donors, old, joint, split, names, scores, draws=16384):
    matched, separate = joint['sites'][site], split['sites'][site]
    if (not donors == old['donors'] == matched['donors'] == separate['donors']
            or matched['reference_draws'] != 1):
        raise ValueError('Changed historical participant order or reference budget')
    previous = ['old:' + k for k in old['methods']]
    labels = previous + ['split:' + k for k in split['methods']] + names
    field = np.column_stack((old['scores'], separate['scores'], scores))
    if (len(previous) != 8401 or len(split['methods']) != 288 or len(names) != 52
            or len(set(labels)) != 8741 or field.shape != (len(donors), len(labels))
            or not np.isfinite(field).all() or field.min() < 0):
        raise ValueError('Inconsistent comparison field')

    def compare(matrix, methods):
        return envelope(matrix, methods, len(methods) - 1, draws, seed=219, two_sites=True)

    # Split evaluates the equal pair via the residual Gram matrix. Joint averages
    # float32 forecasts first, allowing tiny differences.
    average = np.asarray(matched['marker_losses'])[:, joint['methods'].index('joint')].mean(1)
    pair = split['methods'].index('stable_joint+spectrum_joint')
    np.testing.assert_allclose(average, np.asarray(separate['scores'])[:, pair], atol=1e-7, rtol=0.)
    comparisons = dict(field=compare(field, labels),
                       previous=compare(np.column_stack((old['scores'], scores[:, -1])), previous + ['stress']),
                       joint=compare(np.column_stack((average, scores[:, -1])), ['joint', 'stress']))
    for name in INDIVIDUALS[:-1]:
        comparisons[name] = compare(scores[:, [names.index(name), -1]], [name, 'stress'])
    for mode in MODES:
        keys = [mode + '_' + arm for arm in ARMS]
        comparisons[mode + '_paired'] = compare(scores[:, [names.index(k) for k in keys]], keys)
    return comparisons


def run(folder, short):
    models, hashes = load(folder)
    earlier, prior_sha = report_file('short_scores', 'short')
    joint, joint_sha = report_file('joint_transfer', 'joint')
    split, split_sha = report_file('split_transfer', 'split')
    sites = earlier['sites']
    if (earlier['protocol'] != 215 or earlier['reference_cells'] != 16 or joint['short'] != prior_sha
            or {k: len(v['donors']) for k, v in sites.items()} != {'Stanford': 19, 'Berlin': 17}):
        raise ValueError('Unexpected historical cohort or release')
    report = dict(individuals=INDIVIDUALS, hashes=hashes, short=prior_sha,
                  joint=joint_sha, split=split_sha, sites={})
    for site, key, sample, y in released(short, earlier, prior_sha):
        field = predict(models, sample)
        names, losses, marker = score(np.stack([field[k] for k in INDIVIDUALS]), y)
        if report.setdefault('methods', names) != names:
            raise ValueError('Changed comparison order')
        row = report['sites'].setdefault(site, dict(donors=[], scores=[], marker_losses=[]))
        row['donors'].append(key)
        row['scores'].append(losses.tolist())
        row['marker_losses'].append(marker.tolist())
        print(site, len(row['donors']), flush=True)
    for site, old in sites.items():
        row = report['sites'][site]
        row['contrasts'] = assess(site, row['donors'], old, joint, split, report['methods'], np.asarray(row['scores']))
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

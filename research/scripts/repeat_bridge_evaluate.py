"""Compare borrowing 112 same-site paired cells with retaining 16 personal references."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
import torch

from scripts import repeat_bridge_inputs as inputs
from scripts.repeat_joint_evaluate import released, report_file
from scripts.repeat_joint_learning import anchored
from scripts.repeat_panel_holdout import digest
from scripts.repeat_pooled_learning import adapted, new_model, sparse
from scripts.repeat_short_packets import stage, signed
from scripts.repeat_sparse_evaluate import MODES, arrays
from scripts.repeat_sparse_score import CONVENTIONAL, extend
from scripts.repeat_surface_baselines import leaf_cdf, local_models, normalized
from scripts.repeat_surface_confirmation import ordered_loss
from scripts.repeat_surface_score import GRID, envelope

ARMS = ('blind', 'informed')
NETS = tuple(mode + '_' + arm for arm in (*ARMS, 'contextual') for mode in MODES)
INDIVIDUALS = [*CONVENTIONAL[:28], 'indicator_forest', *NETS, 'blind', 'contextual', 'anchored', 'informed']
DUPLICATE = 'stable_informed+spectrum_informed'


def load(folder, weights):
    from scripts.repeat_bridge_learning import network

    models, hashes = {}, {}
    for mode in MODES:
        for directory, label in ((folder, 'bridge'), (weights, 'pooled'), (weights, 'limited')):
            path = directory / (mode + '_' + label + '.pt')
            hashes[path.name] = digest(path)
            if path.with_suffix('.sha256').read_text().split() != [hashes[path.name], path.name]:
                raise ValueError('Different model checkpoint')
            states = torch.load(path, weights_only=True, map_location='cpu')
            if label == 'bridge':
                if set(states) != set(ARMS):
                    raise ValueError('Unexpected bridge arms')
                for arm in ARMS:
                    model = network(informed=arm == 'informed')
                    model.load_state_dict(states[arm])
                    models[mode + '_' + arm] = model.eval()
            elif label == 'pooled':
                model = adapted(new_model())
                model.load_state_dict(states['pooled'])
                models[mode + '_contextual'] = model.eval()
            else:
                model = anchored()
                model.load_state_dict(states['anchored'])
                models[mode + '_anchored'] = model.eval()
    return models, hashes


def indicator_forest(sample):
    """Match forest_shared_2, adding whether each row belongs to the recipient."""
    x, y, query = (sample[k] for k in ('x', 'y', 'query'))
    z = normalized(np.log1p(np.vstack((x, query)).astype(float)))
    train = np.column_stack((z[:128], np.arange(128) < 16))
    new = np.column_stack((z[128:], np.ones(len(query))))
    forest = RandomForestRegressor(n_estimators=128, min_samples_leaf=2, max_features=.7,
                                   random_state=1420, n_jobs=1).fit(train, np.log1p(y.astype(float)))
    labels = (y[:, :, None] <= GRID[:-1]).reshape(128, -1)
    return leaf_cdf(forest, train, new, labels).reshape(len(query), 6, 64)


@torch.inference_mode()
def predict(models, sample):
    if set(sample) - {'x', 'y', 'query', 'ids', 'reference_ids'} or len(sample['query']) != 768:
        raise ValueError('Expected only paired references and visible queries')
    ref, query = arrays(sample)
    field = {k: v.astype('float32') for k, v in local_models(sample['x'], sample['y'], sample['query'])}
    field['indicator_forest'] = indicator_forest(sample).astype('float32')
    for key in NETS:
        model = models[key]
        value = sparse(model, ref, query) if key.endswith('_contextual') else model(ref, query)
        field[key] = value[0].numpy()
    for arm in ('blind', 'contextual'):
        field[arm] = (field['stable_' + arm] + field['spectrum_' + arm]) / 2
    field['anchored'] = sum(models[mode + '_anchored'](ref[:, :16], query)[0].numpy() for mode in MODES) / 2
    field['informed'] = (field['stable_informed'] + field['spectrum_informed']) / 2
    if list(field) != INDIVIDUALS:
        raise ValueError('Inconsistent comparison order')
    return field


def score(cdf, y):
    if (cdf.shape != (len(INDIVIDUALS), len(y), 6, 64) or y.shape != (len(y), 6)
            or not (cdf.min() >= 0 and cdf.max() <= 1 and np.diff(cdf).min() >= -1e-5)):
        raise ValueError('Different distribution or outcome dimensions')
    marker = np.stack([ordered_loss(cdf[:, :, j:j+1], y[:, j:j+1]) for j in range(6)])
    names, losses = extend(INDIVIDUALS, marker)
    names[-1] = 'informed'
    np.testing.assert_allclose(losses[:, names.index(DUPLICATE)], losses[:, -1], rtol=0., atol=1e-7)
    return names, losses.mean(0), losses.T


def recipient_indices(old, donors, helpers):
    keys = old['donors']
    if (len(set(keys)) != len(keys) or len(set(helpers)) != 2 or not set(helpers) <= set(keys)
            or donors != [k for k in keys if k not in helpers]):
        raise ValueError('Changed recipient or helper roster')
    return [keys.index(k) for k in donors]


def recipient_report(earlier, sites):
    """Only these keys are ever passed to the historical outcome reader."""
    if sites.keys() != earlier['sites'].keys():
        raise ValueError('Incomplete study inventory')
    selected = {}
    for site, row in sites.items():
        recipient_indices(earlier['sites'][site], row['donors'], row['helpers'])
        selected[site] = dict(donors=row['donors'])
    return {**earlier, 'sites': selected}


def assess(old, donors, helpers, names, scores, draws=16384):
    indices = recipient_indices(old, donors, helpers)
    previous = ['old:' + k for k in old['methods']]
    labels = previous + names
    earlier = np.asarray([old['scores'][i] for i in indices])
    full = np.column_stack((earlier, scores))
    if (len(previous) != 8401 or len(names) != 2148 or names[-1] != 'informed'
            or len(set(labels)) != 10549 or full.shape != (len(donors), len(labels))
            or not np.isfinite(full).all() or full.min() < 0):
        raise ValueError('Incomplete comparison')
    np.testing.assert_allclose(scores[:, names.index('anchored')], earlier[:, previous.index('old:anchored')],
                               rtol=0., atol=1e-7)
    np.testing.assert_allclose(scores[:, names.index(DUPLICATE)], scores[:, -1], rtol=0., atol=1e-7)

    def compare(matrix, methods):
        return envelope(matrix, methods, len(methods) - 1, draws, seed=219, two_sites=True)

    # The equal pair is the nominee up to floating-point rounding. Keep it
    # in the inclusive sensitivity, and exclude just this identity from distinct.
    unique = [j for j, k in enumerate(labels) if k != DUPLICATE]
    pooled = [j for j, k in enumerate(names) if k != DUPLICATE and 'anchored' not in k]
    contrasts = dict(inclusive=compare(full, labels),
                     distinct=compare(full[:, unique], [labels[j] for j in unique]),
                     pooled_distinct=compare(scores[:, pooled], [names[j] for j in pooled]),
                     previous=compare(np.column_stack((earlier, scores[:, -1])), previous + ['informed']))
    for k in ('blind', 'contextual', 'anchored', 'indicator_forest'):
        contrasts[k] = compare(scores[:, [names.index(k), -1]], [k, 'informed'])
    for mode in MODES:
        keys = [mode + '_' + arm for arm in ARMS]
        contrasts[mode + '_paired'] = compare(scores[:, [names.index(k) for k in keys]], keys)
    return contrasts


def issue(folder, archive, short, models):
    directory = folder / 'forecasts'
    directory.mkdir(exist_ok=True)
    sites, hashes = {}, {}
    for site, key, helpers, sample in inputs.released(archive, short):
        row = sites.setdefault(site, dict(donors=[], helpers=helpers, scores=[], marker_losses=[]))
        if row['helpers'] != helpers or key in hashes or key in helpers:
            raise ValueError('Inconsistent cross-person references')
        cdf = np.stack(list(predict(models, sample).values()))
        path = directory / (key + '.npz')
        # Retain exact arrays and input identity. A restart must reproduce them.
        packet = dict(cdf=cdf, ids=sample['ids'], methods=INDIVIDUALS, helpers=helpers,
                      source=digest(short / 'calibration' / path.name))
        if path.exists():
            with np.load(path) as old:
                if set(old.files) != set(packet):
                    raise ValueError('Unexpected saved forecast fields')
                for k, value in packet.items():
                    np.testing.assert_array_equal(old[k], value)
        else:
            with path.with_suffix('.partial').open('wb') as stream:
                np.savez_compressed(stream, **packet)
            path.with_suffix('.partial').replace(path)
        hashes[key] = digest(path)
        row['donors'].append(key)
        print(site, len(row['donors']), 'issued', flush=True)
    if ({site: len(row['donors']) for site, row in sites.items()} != {'Stanford': 17, 'Berlin': 15}
            or {p.stem for p in directory.glob('*.npz')} != hashes.keys()):
        raise ValueError('Unexpected forecast inventory')
    return sites, hashes


def run(folder, archive, short):
    design = stage(short, 'design')
    for mode in MODES:
        for label in ('pooled', 'limited'):
            signed(short, f'weights/{mode}_{label}.pt', design)
    models, hashes = load(folder, short / 'weights')
    sites, forecasts = issue(folder, archive, short, models)
    # No outcome file or prior score table is opened until both sites are issued.
    earlier, prior_sha = report_file('short_scores', 'short')
    if earlier['protocol'] != 215 or earlier['reference_cells'] != 16:
        raise ValueError('Changed historical reference budget')
    report = dict(individuals=INDIVIDUALS, hashes=hashes, forecasts=forecasts, short=prior_sha,
                  inputs={'213': digest(archive / 'inputs.sha256'), '215': digest(short / 'inputs.sha256')},
                  design=digest(short / 'design.sha256'), markers=earlier['markers'], grid=earlier['grid'],
                  duplicate=DUPLICATE, nominee='informed', sites=sites)
    selected = recipient_report(earlier, sites)
    for site, key, sample, y in released(short, selected, prior_sha):
        path = folder / 'forecasts' / (key + '.npz')
        row = sites[site]
        if (row['donors'][len(row['scores'])] != key or digest(path) != forecasts[key]):
            raise ValueError('Changed forecast or participant')
        with np.load(path, allow_pickle=False) as saved:
            if (saved['methods'].tolist() != INDIVIDUALS or saved['helpers'].tolist() != row['helpers']
                    or saved['source'].item() != digest(short / 'calibration' / path.name)
                    or not np.array_equal(saved['ids'], sample['ids'])):
                raise ValueError('Input identity mismatch')
            names, losses, marker = score(saved['cdf'], y)
        if report.setdefault('methods', names) != names:
            raise ValueError('Inconsistent comparison field')
        row['scores'].append(losses.tolist())
        row['marker_losses'].append(marker.tolist())
    for site, row in sites.items():
        row['contrasts'] = assess(earlier['sites'][site], row['donors'], row['helpers'],
                                  report['methods'], np.asarray(row['scores']))
        print(site, {k: round(v['percent'], 4) for k, v in row['contrasts'].items()}, flush=True)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('archive', type=Path)
    cli.add_argument('short', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    report = run(args.folder, args.archive, args.short)
    with args.output.open('xb') as stream:
        stream.write(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))

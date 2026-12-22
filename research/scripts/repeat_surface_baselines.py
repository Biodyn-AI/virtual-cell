"""Sample-calibrated and historical alternatives for distributional surface-panel completion."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

from scripts.repeat_surface_data import BACKBONE, TARGETS
from scripts.repeat_surface_network import GRID


def normalized(values):
    return (values - values.mean(0)) / np.maximum(.25, values.std(0))


def leaf_cdf(forest, x, query, labels):
    # Each tree contributes its full empirical distribution conditional on its leaf.
    weights = np.zeros((len(query), len(x)))
    for leaves, future in zip(forest.apply(x).T, forest.apply(query).T):
        same = future[:, None] == leaves
        weights += same / same.sum(axis=1, keepdims=True)
    return (weights / len(forest)) @ labels


def monotone(cdf):
    # Rearrangement removes crossing cumulative probabilities.
    return np.sort(cdf.clip(0, 1), axis=-1)


def panel(x, y, query):
    """The packet width identifies the registered input and target order."""
    inputs, targets = BACKBONE, TARGETS
    if x.ndim == 2 and x.shape[1] == 7:
        from scripts.repeat_sparse_keys import INPUTS, TARGETS as SPARSE_TARGETS
        inputs, targets = INPUTS, SPARSE_TARGETS
    if (x.ndim != 2 or x.shape[1] != len(inputs) or y.shape != (len(x), len(targets))
            or query.ndim != 2 or query.shape[1] != len(inputs)):
        raise ValueError('Expected the 20-to-7 or 7-to-6 surface panel')
    return inputs, targets


def local_models(x, y, query):
    _, targets = panel(x, y, query)
    n, m = len(x), len(query)
    all_x = np.log1p(np.vstack((x, query)).astype(float))
    logged = np.log1p(y.astype(float))
    z = normalized(all_x)
    indicators = (y[:, :, None] <= GRID[:-1]).astype(float)
    labels = indicators.reshape(n, -1)
    yield 'marginal', np.tile(indicators.mean(0), (m, 1, 1))
    for label, inputs in [('log', z), ('rank', normalized(rankdata(all_x, axis=0))),
                          ('clr', normalized(all_x - all_x.mean(1, keepdims=True)))]:
        distances = cdist(inputs[n:], inputs[:n])
        for k in (5, 15, 40):
            neighbors = np.argsort(distances, axis=1)[:, :k]
            yield f'neighbors_{label}_{k}', indicators[neighbors].mean(1)
    train, new = z[:n], z[n:]
    for alpha in (1, 25, 100):
        direct = Ridge(alpha=alpha).fit(train, labels).predict(new)
        yield f'ridge_cdf_{alpha}', monotone(direct.reshape(m, len(targets), -1))
        model = Ridge(alpha=alpha).fit(train, logged)
        scatter = np.maximum(.05, np.std(logged - model.predict(train), axis=0))
        values = (np.log(1.5 + GRID[:-1]) - model.predict(new)[:, :, None]) / scatter[None, :, None]
        yield f'ridge_normal_{alpha}', ndtr(values)
    d2 = cdist(z, train, metric='sqeuclidean')
    width = np.median(d2)
    for bandwidth in (.5, 1., 2.):
        # A tiny, tied reference can give zero median distance. The limiting
        # Gaussian similarity is then one on exact matches and zero elsewhere.
        kernel = (d2 == 0).astype(float) if width == 0 else np.exp(-d2 / (bandwidth * width))
        for alpha in (.1, 1.):
            pred = Ridge(alpha=alpha).fit(kernel[:n], labels).predict(kernel[n:])
            yield f'kernel_{bandwidth}_{alpha}', monotone(pred.reshape(m, len(targets), -1))
    for tag, cls in [('extra', ExtraTreesRegressor), ('forest', RandomForestRegressor)]:
        for leaf in (2, 8):
            forest = cls(n_estimators=128, min_samples_leaf=leaf, max_features=.7,
                         random_state=1420, n_jobs=1).fit(train, logged)
            output = leaf_cdf(forest, train, new, labels)
            yield f'{tag}_shared_{leaf}', output.reshape(m, len(targets), -1)
        individual = []
        for j in range(len(targets)):
            forest = cls(n_estimators=96, min_samples_leaf=3, max_features=.8,
                         random_state=1420, n_jobs=1).fit(train, logged[:, j])
            individual.append(leaf_cdf(forest, train, new, indicators[:, j]))
        yield f'{tag}_separate', np.stack(individual, axis=1)


def ranks(x):
    return (rankdata(x, axis=0) - .5) / len(x)


def historical_profiles(source):
    with np.load(source) as bank:
        return np.vstack([ranks(bank[k]) for k in sorted(bank.files)
                          if k.split('_')[0] in {'P1', 'P2', 'P3', 'P4', 'P5', 'P6'}])


def historical_subset(history, x, y, query, size):
    """Sample the original development rows, then match named markers in packet order."""
    inputs, targets = panel(x, y, query)
    original = BACKBONE + TARGETS
    if history.ndim != 2 or history.shape[1] != len(original):
        raise ValueError('Expected the original 27-marker development profiles')
    rows = np.random.default_rng(20261214).choice(len(history), size=size, replace=False)
    subset = history[rows]
    if inputs + targets != original:
        subset = subset[:, [original.index(key) for key in inputs + targets]]
    return subset[:, :len(inputs)], subset[:, len(inputs):]


def transfer_models(history, x, y, query):
    # Each historical value is transported via its donor percentile to the local reference.
    inputs, targets = historical_subset(history, x, y, query, 8192)
    new = ranks(np.vstack((x, query)))[len(x):]
    labels = np.sort(y, axis=0)[np.floor(targets * len(y)).astype(int), np.arange(y.shape[1])]
    neighbors = np.argsort(cdist(new, inputs), axis=1)[:, :128]
    for k in (32, 128):
        nearest = labels[neighbors[:, :k]]
        cdf = np.stack([(nearest <= cut).mean(1) for cut in GRID[:-1]], axis=-1)
        yield f'transfer_neighbors_{k}', cdf
    forest = ExtraTreesRegressor(n_estimators=96, min_samples_leaf=6, max_features=.8,
                                 n_jobs=1, random_state=1420).fit(inputs, targets)
    # Summarize leaf distributions before querying to avoid an all-cells comparison matrix.
    future = np.zeros((len(query), y.shape[1], len(GRID)-1))
    indicators = (labels[:, :, None] <= GRID[:-1]).reshape(len(labels), -1)
    for tree in forest.estimators_:
        leaves = tree.apply(inputs)
        node = tree.apply(new)
        totals = np.zeros((tree.tree_.node_count, indicators.shape[1]), dtype=np.float32)
        np.add.at(totals, leaves, indicators)
        future += (totals[node] / np.bincount(leaves)[node, None]).reshape(future.shape)
    yield 'transfer_forest', future / len(forest)


def predict(history, x, y, query):
    field = dict(local_models(x, y, query))
    field.update(transfer_models(history, x, y, query))
    field['transfer_local_forest'] = (field['extra_separate'] + field['transfer_forest']) / 2
    field['transfer_local_neighbors'] = (field['neighbors_rank_15'] + field['transfer_neighbors_32']) / 2
    return field


def issue(source, destination, history):
    with np.load(source) as sample:
        x, y, query, ids = (sample[k] for k in ('x', 'y', 'query', 'ids'))
    field = predict(history, x, y, query)
    np.savez_compressed(destination, ids=ids, names=list(field), cdf=np.array(list(field.values()), dtype='float32'),
                        source=hashlib.sha256(source.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--stride', type=int, default=1)
    args = parser.parse_args()
    directory = args.root / 'traditional'
    directory.mkdir(exist_ok=True)
    historical = historical_profiles(args.root / 'development.npz')
    for source in sorted((args.root / 'calibration').glob('*.npz'))[args.start::args.stride]:
        output = directory / source.name
        if not output.exists():
            issue(source, output, historical)
            print(source.stem, flush=True)

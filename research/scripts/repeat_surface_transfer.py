"""Supply historical donor examples and same-sample calibration to pretrained predictors."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from scipy.special import ndtri

from scripts.repeat_surface_baselines import historical_profiles, historical_subset, ranks
from scripts.repeat_surface_network import GRID
from scripts.repeat_surface_public import tabdpt, tabicl


def aligned(history, x, y, query):
    """Match historical marker marginals to the local donor by quantile transport."""
    inputs, targets = historical_subset(history, x, y, query, 640)
    within = ranks(np.vstack((x, query)))
    augmented = np.column_stack((np.vstack((within[:len(x)], inputs)),
                                 np.r_[np.ones(len(x)), np.zeros(len(inputs))]))
    query_augmented = np.column_stack((within[len(x):], np.ones(len(query))))
    # Inverse-normal transform all marker ranks while retaining the sample indicator.
    for values in (augmented, query_augmented):
        values[:, :-1] = ndtri(values[:, :-1])
    proxies = np.sort(y, axis=0)[np.floor(targets * len(y)).astype(int), np.arange(y.shape[1])]
    return augmented, np.vstack((y, proxies)), query_augmented


def predict(source, destination, history, estimator, assets):
    with np.load(source) as sample:
        x, y, query = aligned(history, sample['x'], sample['y'], sample['query'])
        ids = sample['ids']
    columns = []
    for target in y.T:
        if np.ptp(target) == 0:
            cdf = np.tile(target[0] <= GRID[:-1], (len(query), 1))
        else:
            cdf = estimator(x, np.log1p(target.astype(float)), query, assets)
        columns.append(cdf)
    output = np.stack(columns, axis=1).clip(0, 1).astype('float32')
    if not np.isfinite(output).all() or np.any(np.diff(output) < -1e-5):
        raise ValueError('Invalid historical forecast distribution')
    np.savez_compressed(destination, ids=ids, cdf=output,
                        source=hashlib.sha256(source.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', choices=['tabdpt', 'tabicl'])
    parser.add_argument('root', type=Path)
    parser.add_argument('assets', type=Path)
    args = parser.parse_args()
    estimator = {'tabdpt': tabdpt, 'tabicl': tabicl}[args.engine]
    history = historical_profiles(args.root / 'development.npz')
    folder = args.root / 'public' / ('transfer_' + args.engine)
    folder.mkdir(exist_ok=True, parents=True)
    for path in sorted((args.root / 'calibration').glob('*.npz')):
        output = folder / path.name
        if not output.exists():
            predict(path, output, history, estimator, args.assets)
            print(path.stem, flush=True)

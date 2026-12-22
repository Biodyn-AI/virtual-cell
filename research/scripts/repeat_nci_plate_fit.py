"""Paired middle-dose regressors with and without local plate information."""
import argparse
from pathlib import Path

import numpy as np
from scripts.repeat_nci_combination_neural import train


COLUMNS = tuple(f'{group}_{value}' for group in ('run', 'plate')
                for value in ('growth', 'control', 'zero', 'reserve', 'elevated', 'n')) + (
                    'a_present', 'b_present')


def inputs(packet, *, measured):
    """Match initialization by keeping all fourteen extra columns in both arms."""
    names = packet['features'].tolist()
    count = int(packet['original_width'])
    added = [names.index(k) for k in COLUMNS]
    if min(added) < count or len(set(names)) != len(names):
        raise ValueError('Ambiguous plate inputs')
    arm = dict(packet, features=np.array(names[:count]+list(COLUMNS)))
    for k in ('x', 'q'):
        values = packet[k][:, added]
        arm[k] = np.column_stack((packet[k][:, :count], values if measured else np.zeros_like(values)))
    return arm


def boosts(packet):
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    forecasts = {}
    for base in ('direct', 'nci', 'physical'):
        x, y, q = packet['x'], packet['y'], packet['q']
        if base == 'direct':
            shift = 0.
        else:
            column = packet['features'].tolist().index(base)
            y = y-x[:, column]
            shift = q[:, column]
        estimators = {
            'cat': CatBoostRegressor(iterations=450, learning_rate=.08, depth=7, loss_function='MAE',
                                     verbose=False, random_seed=42, thread_count=1, allow_writing_files=False),
            'light': LGBMRegressor(objective='mae', n_estimators=380, learning_rate=.067, n_jobs=1,
                                   random_state=42, verbosity=-1),
            'xgb': XGBRegressor(objective='reg:absoluteerror', n_estimators=320, learning_rate=.075,
                                max_depth=7, tree_method='hist', random_state=42, n_jobs=1),
        }
        for method, model in estimators.items():
            forecasts[method+'_'+base] = shift + model.fit(x, y).predict(q)
            print(method, base, flush=True)
    return forecasts


def fit(root, site, group):
    import torch

    torch.set_num_threads(1)
    with np.load(root / f'{site}_held.npz') as source:
        packet = dict(source)
    path = root / f'{site}_{group}.npz'
    if path.exists():
        raise FileExistsError(path)
    if group == 'trees':
        forecasts = boosts(inputs(packet, measured=True))
    else:
        forecasts = {}
        for variant in ('zero', 'plate'):
            branch = inputs(packet, measured=variant == 'plate')
            for seed in range(21, 26):
                forecasts[f'{variant}_{group}_{seed}'] = train(branch, group, seed, 'cpu')
                print(site, variant, group, seed, flush=True)
    values = np.column_stack(list(forecasts.values()))
    if len(values) != len(packet['ids']) or not np.isfinite(values).all():
        raise ValueError('Incomplete growth predictions')
    with path.open('xb') as f:
        np.savez_compressed(f, ids=packet['ids'], names=list(forecasts), values=values)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('site', choices=['FF','FG'])
    cli.add_argument('group', choices=['direct','adaptive','trees'])
    args = cli.parse_args()
    fit(args.folder, args.site, args.group)

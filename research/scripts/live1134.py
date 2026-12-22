"""Local pilot and later-window checks with two spatial scales of collective movement."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
import tifffile

from scripts import live1131 as live
from scripts import live1131_fit as fit


def features(xy, x, direction):
    """Estimate radial expansion from neighbors at the time of forecast only."""
    gap = cdist(xy, xy)
    unit = (xy[None] - xy[:, None])/np.maximum(gap[:, :, None], 1.e-6)
    past = direction[:, :3]
    signals = [x]
    for radius in (1.25, 4):
        kernel = np.exp(-.5*(gap/radius)**2)
        np.fill_diagonal(kernel, 0)
        weights = kernel/np.maximum(kernel.sum(1, keepdims=True), 1.e-10)
        for velocity in (past[:, -1], past.mean(1)):
            local = weights@velocity
            radial = np.sum(unit*(velocity[None]-velocity[:, None]), axis=2)
            signals.extend([(weights*radial).sum(1), np.linalg.norm(local, axis=1),
                            (velocity*local).sum(1), np.linalg.norm(velocity-local, axis=1)])
        signals.extend([kernel.sum(1), weights@x[:, 11], weights@x[:, 19]])
    for idx in ([5, 8, 11], [17, 18, 19]):
        d = x[:, idx]
        signals.extend([abs(d).max(1), np.abs(d).sum(1), np.abs(d[:, -1]-d[:, :-1].mean(1))])
    return np.column_stack(signals)


def schedule(key, late):
    if key.startswith('Raw'):
        first = 39 if late else 0
        return range(first, first+37, 3)
    if late:
        raise ValueError('No later Colorado sequence')
    return range(1, 14)


def extend(root, key, late):
    if key.startswith('Raw'):
        movie = tifffile.memmap(root/'Turku'/f'{key}_C1.tif', mode='r')
        pixels = (movie[t] for t in schedule(key, late))
    else:
        pixels = (tifffile.imread(root/'Colorado'/f'{key}_F0001_T{t:04d}_Z0001_C01.tif')[::2, ::2]
                  for t in schedule(key, late))
    detections = [live.segment(a, 30) for a in pixels]
    rows = live.examples(detections)
    if not late:
        with np.load(root/'features'/f'{key}.npz') as prev:
            for k, v in rows.items():
                np.testing.assert_array_equal(prev[k], v)
    extended = []
    for t in np.unique(rows['clock']):
        sel = rows['clock'] == t
        xy = detections[t][rows['index'][sel], :2]
        extended.append(features(xy, rows['x'][sel], rows['direction'][sel]))
    rows['x'] = np.vstack(extended)
    path = root/'collective'/('late' if late else 'early')/'features'/f'{key}.npz'
    with path.open('xb') as f:
        np.savez(f, **rows)


def forecast(root, site, task):
    windows = ['early'] + (['late'] if site == 'Turku' else [])
    blocks = [fit.load(root/w, site) for w in windows]
    rows = {k: np.concatenate([a[k] for a in blocks]) for k in blocks[0]}
    is_early = np.arange(len(rows['x'])) < len(blocks[0]['x'])
    query = rows['clock'] >= 7
    pred = {}
    for fold in range(3):
        train, hold = fit.split(rows['group'], rows['clock'], fold)
        select = np.repeat(hold[query], 2 if task == 'motion' else 1)
        for mode, width in [('old', 26), ('collective', rows['x'].shape[1])]:
            design = {**rows, 'x': rows['x'][:, :width]}
            x, y = fit.training(design, is_early & train, task)
            q = fit.design(design['x'][hold], rows['direction'][hold], task)
            out = fit.learn(x, y, q, fit.weights(len(y)), task)
            for k, v in out.items():
                pred.setdefault(mode+'_'+k, np.full(len(select), np.nan))[select] = v
        print(site, task, fold, flush=True)
    matrix = np.column_stack(list(pred.values())).reshape(query.sum(), -1, len(pred))
    assert np.isfinite(matrix).all()
    for window in windows:
        keep = (is_early == (window == 'early')) & query
        ids = {k: rows[k][keep] for k in ('field', 'clock', 'index', 'group')}
        with (root/window/f'{site}_{task}.npz').open('xb') as f:
            np.savez(f, **ids, names=list(pred), pred=matrix[keep[query]])


if __name__ == '__main__':
    root, site = Path(sys.argv[1]), sys.argv[2]
    base = root/'collective'
    for window in ('late', 'early'):
        (base/window/'features').mkdir(exist_ok=True, parents=True)
    keys = sorted(set(fit.load(root, site)['field']))
    with ProcessPoolExecutor(2) as pool:
        tasks = [pool.submit(extend, root, key, late) for key in keys
                 for late in ([False, True] if site == 'Turku' else [False])]
        for task in tasks:
            task.result()
        jobs = [pool.submit(forecast, base, site, t) for t in ['motion', 'area', 'link']]
        for task in jobs:
            task.result()

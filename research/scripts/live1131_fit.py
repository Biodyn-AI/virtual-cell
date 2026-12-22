"""Reciprocal and early-pilot transfer of link, size and displacement forecasts."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import (ExtraTreesRegressor, ExtraTreesClassifier,
                              HistGradientBoostingRegressor, HistGradientBoostingClassifier)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

SITES = ('Colorado', 'Turku')
TASKS = ('area', 'motion', 'link')


def expected(root, site):
    if site == 'Colorado':
        roster = {f'{letter}-{i:02d}' for letter in 'CDE' for i in range(2, 12)}
        if (root/'restricted28').exists():
            roster -= {'E-06', 'E-08'}
        return roster
    return {f'Raw_{c}{gel}_R{r}' for c in ('CTRL', 'MYO10') for gel in ('', '_Collagen')
            for r in range(1, 4)}


def load(root, site):
    pattern = '?-??.npz' if site == 'Colorado' else 'Raw_*.npz'
    paths = sorted((root/'features').glob(pattern))
    if {p.stem for p in paths} != expected(root, site):
        raise ValueError(f'Unexpected set of {site} fields')
    rows = []
    for path in paths:
        group = 'CDE'.index(path.stem[0]) if site == 'Colorado' else int(path.stem[-1])-1
        with np.load(path) as a:
            n = len(a['clock'])
            rows.append(dict(field=np.repeat(path.stem, n), group=np.repeat(group, n),
                             **{k: a[k] for k in ('clock', 'index', 'x', 'direction', 'target')}))
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def split(group, clock, fold):
    return ((group != fold) & (clock <= 6), (group == fold) & (clock >= 7))


def design(x, v, task):
    if task == 'motion':
        return np.column_stack([np.repeat(x, 2, axis=0), v.transpose(0, 2, 1).reshape(-1, 5)])
    return x


def offset(x, task):
    return -.4*x[:, 20] if task == 'area' else .25*(x[:, -3]+x[:, -2])


def weights(*sizes):
    n = sum(sizes)
    return np.concatenate([np.full(m, n/(len(sizes)*m)) for m in sizes])


def learn(x, y, q, weight, task):
    classification = task == 'link'
    pred = {'mean': np.full(len(q), np.average(y, weights=weight))}
    if task == 'motion':
        # The same transformation across all velocities eliminates sign preference.
        x = np.concatenate([x, x.copy()])
        x[len(y):, -5:] *= -1
        y = np.r_[y, -y]
        weight = np.tile(weight, 2)
        pred.update(static=np.zeros(len(q)), velocity=q[:, -3], past=q[:, -5:-2].mean(1),
                    neighbors=q[:, -2], drift=q[:, -1])
    elif task == 'area':
        pred.update(static=np.zeros(len(q)), velocity=q[:, 11], past=q[:, [5, 8, 11]].mean(1))
    else:
        pred.update(always=np.ones(len(q)))
    linear = LogisticRegression(max_iter=500) if classification else Ridge(alpha=30)
    scale = StandardScaler().fit(x, sample_weight=weight)
    linear.fit(scale.transform(x), y, sample_weight=weight)
    z = scale.transform(q)
    pred['linear'] = linear.predict_proba(z)[:, 1] if classification else linear.predict(z)
    extra = ExtraTreesClassifier if classification else ExtraTreesRegressor
    boost = HistGradientBoostingClassifier if classification else HistGradientBoostingRegressor

    def trees(adjusted):
        residual = y - offset(x, task) if adjusted else y
        addition = offset(q, task) if adjusted else 0
        methods = [extra(n_estimators=36, min_samples_leaf=24, max_features=.7, random_state=1131),
                   boost(max_iter=80, max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=1,
                         learning_rate=.065, random_state=1131, early_stopping=False)]
        for label, method in zip(('extra', 'boost'), methods):
            method.fit(x, residual, sample_weight=weight)
            forecast = method.predict_proba(q)[:, 1] if classification else method.predict(q)
            pred[('residual_' if adjusted else '')+label] = forecast+addition

    trees(False)
    pred['average'] = (pred['linear']+pred['extra']+pred['boost'])/3
    if classification:
        pred['model'] = .15*pred['linear']+.40*pred['extra']+.45*pred['boost']
    else:
        pred['physical'] = offset(q, task)
        trees(True)
        pred['model'] = (.30*pred['extra']+.25*pred['boost']+.20*pred['residual_extra']
                         +.20*pred['residual_boost']+.05*pred['linear'])
    return pred


def training(rows, mask, task):
    col = {'area': [0], 'motion': [1, 2], 'link': [3]}[task]
    keep = mask & np.isfinite(rows['target'][:, col[0]])
    return (design(rows['x'][keep], rows['direction'][keep], task),
            rows['target'][keep][:, col].ravel())


def issue(root, task, site):
    src = load(root, SITES[1-SITES.index(site)])
    dst = load(root, site)
    source, ys = training(src, src['clock'] >= 3, task)
    test = dst['clock'] >= 7
    q = design(dst['x'][test], dst['direction'][test], task)
    direct = learn(source, ys, q, weights(len(ys)), task)
    forecasts = {'direct_'+k: v for k, v in direct.items()}
    for fold in range(3):
        train, hold = split(dst['group'], dst['clock'], fold)
        select = np.repeat(hold[test], 2 if task == 'motion' else 1)
        local, yl = training(dst, train, task)
        for label, x, y, w in [('local', local, yl, weights(len(yl))),
                               ('pooled', np.vstack((source, local)), np.r_[ys, yl], weights(len(ys), len(yl)))]:
            p = learn(x, y, q[select], w, task)
            for k, values in p.items():
                forecasts.setdefault(label+'_'+k, np.full(len(q), np.nan))[select] = values
        print(site, task, fold, len(source), len(local), select.sum(), flush=True)
    for k in direct:
        forecasts['adapt_'+k] = (.1*direct[k]+.5*forecasts['local_'+k]+.4*forecasts['pooled_'+k])
    p = np.column_stack(list(forecasts.values()))
    assert np.isfinite(p).all()
    ids = {k: dst[k][test] for k in ('field', 'clock', 'index', 'group')}
    with (root/f'{site}_{task}.npz').open('xb') as f:
        np.savez(f, **ids, names=list(forecasts), pred=p.reshape(test.sum(), -1, p.shape[1]))


if __name__ == '__main__':
    root = Path(sys.argv[1])
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(issue, root, t, s) for t in ('motion', 'area', 'link') for s in SITES]
        for job in jobs:
            job.result()

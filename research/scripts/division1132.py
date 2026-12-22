"""Forward-calibrated split probabilities using only completed pilot horizons."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

from scripts import division1058_projection as source

SITES = ('Clemson20', 'Clemson10', 'Granada')
INPUT = '2026-12-14-division-live-history'


def cutoff(x, lag, hour):
    done = x[:, 0]+2 <= hour
    return x[done], lag[done]


def classes(lag, half):
    return (np.maximum(lag, 0) + half-1)//half


def features(x, site):
    # Avoid absolute clock saturation and arbitrary cross-microscope pixel sizes.
    z = x[:, 1:].copy()
    z[:, 14] = x[:, 15]-{'Granada': 6., 'Clemson20': 7., 'Clemson10': 5.6}[site]
    age = np.minimum(x[:, 1], 30)
    area, shape = x[:, 17], x[:, 18]
    early_area = (x[:, 19]-area)/3
    early_shape = (x[:, 20]-shape)/3
    return np.column_stack([z, age*x[:, 2], np.minimum(12, age-x[:, 4]),
                            area-early_area, shape-early_shape, area+shape,
                            area-shape, x[:, 13]-area, x[:, 14]-shape,
                            area/(.05+x[:, 26]), shape/(.05+x[:, 27]),
                            np.log((.03+x[:, 23])/(.03+x[:, 24])),
                            np.full(len(x), int(site == 'Granada'))]).astype('f')


def losses(field, y, p):
    return np.array([np.mean((p[field == i]-y[field == i, None])**2, axis=0)
                     for i in np.unique(field)])


def fusion(p, y, field):
    # Penalize departure from the equal mixture by a fixed pseudo-sample.
    _, code, size = np.unique(field, return_inverse=True, return_counts=True)
    wt = len(field)/(len(size)*size[code])
    error = p-y[:, None]
    gram = error.T @ (wt[:, None]*error)
    initial = np.full(p.shape[1], 1/p.shape[1])
    gram += 6*np.eye(len(initial))
    gram /= max(1, np.max(gram))
    fit = minimize(lambda v: v@gram@v, initial, jac=lambda v: 2*gram@v, method='SLSQP',
                   constraints=[dict(type='eq', fun=lambda v: v.sum()-1)],
                   bounds=[(0, 1)]*len(initial), tol=1.e-11)
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def read(site, kind):
    rel = f'{INPUT}/{site}/{kind}.npz'
    path = source.checked(source.old.b.BASE/rel, source.source(site)[rel])
    with np.load(path) as f:
        return dict(f)


def learn(x, y, q, weight, method):
    binary = y > 0
    opts = dict(iterations=185, depth=6, learning_rate=.075, l2_leaf_reg=3,
                random_seed=1132, thread_count=3, verbose=False, allow_writing_files=False)

    def estimate(mask, labels):
        return CatBoostClassifier(**opts).fit(x[mask], labels[mask],
            sample_weight=weight[mask]).predict_proba(q, thread_count=3)

    if method == 'xgb':
        fit = XGBClassifier(n_jobs=3, max_depth=5, n_estimators=140, learning_rate=.07,
                            min_child_weight=5, subsample=.85, colsample_bytree=.85,
                            tree_method='hist', random_state=1132)
        return fit.fit(x, binary, sample_weight=weight).predict_proba(q)[:, 1]
    if method == 'hazard':
        first = estimate(slice(None), y == 1)[:, 1]
        late = estimate(y != 1, y > 1)[:, 1]
        return first + (1-first)*late
    if method == 'clock':
        return 1-estimate(slice(None), y)[:, 0]
    return estimate(slice(None), binary)[:, 1]


def blocks(pilot, query, hour):
    train, queries, inputs = {}, {}, {}
    for site, p in pilot.items():
        x, dt = cutoff(p['x'], p['lag'], hour)
        train[site] = features(x, site), classes(dt, 1 if site == 'Granada' else 2)
        if hour == 36:
            clock = p['x'][:, 0]
            idx = (clock >= 36) & (clock % 2 == 0) & (clock+2 <= 48)
            packet = {k: v[idx] for k, v in p.items()}
        else:
            packet = query[site]
        queries[site] = features(packet['x'], site)
        inputs[site] = packet
    output = {site: {} for site in SITES}

    def fit(sites, tests, methods, label):
        x = np.concatenate([train[s][0] for s in sites])
        y = np.concatenate([train[s][1] for s in sites])
        q = np.concatenate([queries[s] for s in tests])
        # Prevent Granada from overwhelming the small panels, while retaining
        # more weight for a larger effective sample.
        w = np.concatenate([np.full(len(train[s][1]), len(train[s][1])**(-.5)) for s in sites])
        w /= w.mean()
        splits = np.cumsum([len(queries[s]) for s in tests])[:-1]
        for method in methods:
            print(hour, sites, method, flush=True)
            probs = learn(x, y, q, w, method)
            for s, prob in zip(tests, np.split(probs, splits), strict=True):
                output[s][label+method] = prob

    for s in SITES:
        fit([s], [s], ('direct', 'hazard', 'clock', 'xgb'), 'local_')
    fit(SITES, SITES, ('direct', 'hazard', 'xgb'), 'pool_')
    # Reuse the local Granada fit for both external Clemson forecasts by refitting
    # the deterministic rule on Granada alone with the external queries.
    fit(['Granada'], SITES[:2], ('hazard',), 'external_')
    fit(SITES[:2], ['Granada'], ('hazard',), 'external_')
    return inputs, output


def issue(folder):
    pilot = {s: read(s, 'pilot') for s in SITES}
    valid, controls = blocks(pilot, None, 36)
    weights = {}
    for site, val in valid.items():
        forecasts = np.column_stack(list(controls[site].values()))
        # Opposite-lab rules are stress tests, outside the local mixture.
        weights[site] = fusion(forecasts[:, :-1], val['lag'] > 0, val['field'])
        with (folder/f'{site}_pilot.npz').open('xb') as f:
            np.savez(f, **val, pred=forecasts, names=list(controls[site]), weight=weights[site])
    query = {s: read(s, 'query') for s in SITES}
    _, models = blocks(pilot, query, 48)
    for site, candidates in models.items():
        assert list(candidates) == list(controls[site])
        preds = np.column_stack(list(candidates.values()))[:, :-1]
        candidates['equal'] = preds.mean(1)
        candidates['forward'] = preds @ weights[site]
        with (folder/f'{site}.npz').open('xb') as f:
            np.savez(f, **query[site], pred=np.column_stack(list(candidates.values())),
                     names=list(candidates), weight=weights[site])


if __name__ == '__main__':
    issue(Path(sys.argv[1]))

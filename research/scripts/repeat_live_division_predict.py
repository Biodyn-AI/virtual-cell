"""Fit division forecasts using only pilot outcomes and causal tracking features."""

import argparse
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def combine_risks(early, conditional):
    """Add the probability of a split later in the horizon conditional on no imminent split."""
    return early + (1 - early) * conditional


def evidence_factor(recent, count, base_rate):
    """Shrink the ratio of divisions per six hours toward the pilot rate by four events."""
    return (6 * count * recent + 4) / (3 * count * base_rate + 4)


def boost(x, y, q, depth=4):
    learner = XGBClassifier(max_depth=depth, learning_rate=.075, n_estimators=110,
                            min_child_weight=5, reg_lambda=4., subsample=.85,
                            colsample_bytree=.85, n_jobs=4, random_state=17, tree_method="hist")
    return learner.fit(x, y).predict_proba(q)[:,1].astype(float)


def mechanism(x, lag, q, steps_per_hour):
    # The current morphology may identify a split in progress, while the
    # remainder of the two-hour window depends on longer-term maturation.
    first = (lag > 0) & (lag <= steps_per_hour // 2)
    delayed = ~first
    imminent = boost(x, first, q, 4)
    remaining = boost(x[delayed], lag[delayed] > 0, q, 4)
    return combine_risks(imminent, remaining)


def lineage_clock(x):
    """Expand elapsed age and birth status as for the released imaging regression."""
    age, born = x[:,1], x[:,2]
    return np.column_stack([np.log1p(age), np.log1p(age)*born, born, age/24, (age/24)**2,
                            x[:,10], x[:,4], x[:,3], x[:,11:]])


def binned_age_clock(x, y, q):
    def group(matrix):
        return np.minimum(9, np.floor(matrix[:, 1]/4)).astype(int) + 10*matrix[:, 2].astype(int)
    training = group(x)
    prior = 20*y.mean()
    frequency = (np.bincount(training, weights=y, minlength=20)+prior) / (np.bincount(training, minlength=20)+20)
    return frequency[group(q)]


def predict(x, lag, q, steps_per_hour):
    """Return one probability per decision and method. Never pool future query clocks."""
    y = lag > 0
    n = len(y)
    if len(x) != n or len(q) == 0 or np.unique(y).size != 2:
        raise ValueError("A pilot with both outcomes and a nonempty query are required")
    base_rate = y.mean()
    result = {"pilot":np.full(len(q), base_rate), "zero":np.zeros(len(q))}
    # Use the same deterministic context for both public classifiers and small-pilot controls.
    contexts = np.sort(np.random.default_rng(20261214).choice(n, min(n, 1536), replace=False))
    result['context_boost'] = boost(x[contexts], y[contexts], q)
    result['context_phase'] = mechanism(x[contexts], lag[contexts], q, steps_per_hour)
    for name, cols in [('age', [1,2]), ('lineage', list(range(11))), ('logistic', slice(None))]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.1,max_iter=400))
        result[name] = model.fit(x[:,cols], y).predict_proba(q[:,cols])[:,1]
    clock = make_pipeline(StandardScaler(), LogisticRegression(C=.1,max_iter=400))
    result['imaging_clock'] = clock.fit(lineage_clock(x), y).predict_proba(lineage_clock(q))[:,1]
    result['age_bins'] = binned_age_clock(x,y,q)
    result['boost'] = boost(x, y, q)
    result['deep_boost'] = boost(x, y, q, 7)
    result['phase'] = mechanism(x, lag, q, steps_per_hour)
    result['phase_no_lineage'] = mechanism(np.delete(x, np.s_[1:8], axis=1), lag,
                                           np.delete(q, np.s_[1:8], axis=1), steps_per_hour)
    print("Computed phase and direct forecasts", n, len(q), flush=True)
    # Bootstrap trees subsample a fixed count independently in each tree.
    for name, cls in [('extra', ExtraTreesClassifier), ('forest', RandomForestClassifier)]:
        ensemble = cls(n_estimators=96, min_samples_leaf=8, random_state=14, n_jobs=3,
                       max_samples=min(45000,n), bootstrap=True, max_features="sqrt")
        result[name] = ensemble.fit(x,y).predict_proba(q)[:,1]
    hist = HistGradientBoostingClassifier(max_iter=100, learning_rate=.08, l2_regularization=4,
                                          max_leaf_nodes=19, early_stopping=False, random_state=24)
    result['hist'] = hist.fit(x, y).predict_proba(q)[:,1]
    cols = [0,1,2,6,8,13,16]
    calibration = np.random.default_rng(20261214).choice(n, min(n,50000), replace=False)
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=64, n_jobs=3,
                                                               weights='distance',algorithm='kd_tree'))
    result['neighbors'] = knn.fit(x[calibration][:,cols],y[calibration]).predict_proba(q[:,cols])[:,1]
    result['generic'] = np.mean([result[k] for k in ('extra','forest','hist','boost','deep_boost')],axis=0)
    result['trees'] = (result['extra'] + result['forest']) / 2
    result['boost_average'] = np.mean([result[k] for k in ('boost','deep_boost','hist')],axis=0)
    rate = evidence_factor(q[:,10], np.exp(q[:,9]), base_rate)
    result['recent_rate'] = np.minimum(.99, base_rate * rate)
    result['phase_blend'] = .60*result['phase'] + .25*result['generic'] + .15*result['trees']
    result['local_phase'] = np.clip(result['phase_blend'] * np.sqrt(rate), 0, 1)
    result['local_generic'] = np.clip(result['generic'] * np.sqrt(rate), 0, 1)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('--development', action='store_true')
    args = cli.parse_args()
    folder = args.folder
    with np.load(folder/'pilot.npz') as pilot:
        x, lag = pilot['x'], pilot['lag']
        if x[:,0].max() > 46:
            raise ValueError("Pilot uses measurements beyond the 48-hour cutoff")
        if args.development:
            keep = (x[:,0]>=32) & (x[:,0]%2==0)
            q, field, key = x[keep], pilot['field'][keep], pilot['key'][keep]
            y = lag[keep] > 0
            train = x[:,0]<=30
            x, lag = x[train],lag[train]
        else:
            with np.load(folder/'query.npz') as query:
                assert set(query.files) == {'x','field','key'}
                q, field, key = query['x'],query['field'],query['key']
                assert np.all((q[:,0]>=48) & (q[:,0]<=70))
    fps = 2 if folder.name=='Granada' else 4
    forecasts = predict(x, lag, q, fps)
    if not args.development:
        rows = np.sort(np.random.default_rng(20261214).choice(len(x), 1536, replace=False))
        small = predict(x[rows],lag[rows],q,fps)
        with (folder/'small.npz').open('xb') as stream:
            np.savez_compressed(stream, field=field, key=key, contexts=rows, names=list(small),
                                prob=np.column_stack(list(small.values())))
    if args.development:
        for name, p in forecasts.items():
            error = (y-p)**2
            print(name, np.mean([error[field==g].mean() for g in np.unique(field)]),flush=True)
    values = np.column_stack(list(forecasts.values()))
    assert np.all((values>=0)&(values<=1))
    output = 'development.npz' if args.development else 'candidate.npz'
    with (folder/output).open('xb') as stream:
        np.savez_compressed(stream, field=field, key=key, names=list(forecasts), prob=values)

"""Identify growth forecasts at risk of a large error before reading receiving outcomes."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts.repeat_nci_surface_assignment import _intervals


def events(estimate, observed):
    """Treat the eight noncentral wells as one decision."""
    if (estimate.ndim != 2 or estimate.shape[1] != 8 or not len(estimate)
            or observed.shape != estimate.shape or not np.isfinite(estimate).all()
            or not np.isfinite(observed).all()):
        raise ValueError('Require matching eight-position grids')
    return (np.abs(estimate-observed).mean(1) >= 10.).astype(int)


def design(bank, members, lines, levels, peers):
    """Keep the original forecast order, with the four panel summaries last for ablations."""
    if (len(set(members)) != 10 or len(members) != 10 or len(set(levels)) != len(levels)
            or peers.shape != (len(lines), 4)):
        raise ValueError('Require ten original members and matching control summaries')
    common = .5*(bank['pooled']+bank['neural_stack'])
    names = ('nci', 'minimum', 'tree_stack', 'neural_stack', 'pooled', 'per_dose')
    spread = np.std(np.stack([bank[k] for k in members]), axis=0)
    x = np.column_stack([common, *(bank[k] for k in names), spread,
                         lines[:, None] == np.asarray(levels), peers])
    if x.shape != (len(lines), 68+len(levels)) or not np.isfinite(x).all():
        raise ValueError('Incomplete growth inputs')
    return x


def models(x, target, q, lines, query_lines, pairs, *, trees=192, iterations=100):
    """Train the same three probability estimates on all three sets of predictors."""
    _, code, counts = np.unique(pairs, return_inverse=True, return_counts=True)
    weight = len(pairs)/(len(counts)*counts[code])
    prevalence = np.average(target, weights=weight)
    by_line = {}
    for key in np.unique(lines):
        use = lines == key
        by_line[key] = (weight[use] @ target[use]+100.*prevalence)/(weight[use].sum()+100.)
    bank = dict(constant=np.full(len(q), prevalence),
                by_line=np.array([by_line.get(k, prevalence) for k in query_lines]))

    scaler = StandardScaler().fit(x, sample_weight=weight)
    logit = LogisticRegression(C=.1, max_iter=2000, random_state=291)
    logit.fit(scaler.transform(x), target, sample_weight=weight)
    bank['logistic'] = logit.predict_proba(scaler.transform(q))[:, 1]
    forest = RandomForestClassifier(n_estimators=trees, min_samples_leaf=20, random_state=291, n_jobs=1)
    forest.fit(x, target, sample_weight=weight)
    bank['forest'] = forest.predict_proba(q)[:, 1]

    for arm, end in [('no_panel', -4), ('no_dispersion', -1), ('full', None)]:
        methods = {'extra': ExtraTreesClassifier(n_estimators=trees, min_samples_leaf=20,
                                                 random_state=291, n_jobs=1)}
        for leaves in (7, 31):
            methods[str(leaves)] = HistGradientBoostingClassifier(
                max_iter=iterations, learning_rate=.05, max_leaf_nodes=leaves,
                min_samples_leaf=50, l2_regularization=1., early_stopping=False, random_state=291)
        for tag, model in methods.items():
            model.fit(x[:, :end], target, sample_weight=weight)
            bank[arm+'_'+tag] = model.predict_proba(q[:, :end])[:, 1]
        bank[arm] = np.mean([bank[arm+'_'+tag] for tag in methods], axis=0)
    return {k: v.clip(1.e-5, 1.-1.e-5) for k, v in bank.items()}


def line_assignment(pairs, lines, probability, target, *, draws=32768, shuffles=1000):
    """Move entire line estimates within a pair, after collapsing repeated grids."""
    frame = pd.DataFrame(dict(pair=pairs, line=lines, p=probability, y=target))
    pooled = frame.groupby(['pair', 'line'], sort=True).mean().reset_index()
    pooled = pooled[pooled.groupby('pair').line.transform('size') > 1].reset_index(drop=True)
    if pooled.empty:
        raise ValueError('No pairs have multiple lines')
    rng = np.random.default_rng(20261217291)
    shuffled = np.zeros(shuffles)
    gain = np.empty(len(pooled))
    scores = []
    for idx in pooled.groupby('pair', sort=True).indices.values():
        p, y = pooled.iloc[idx][['p', 'y']].to_numpy().T
        correct = (p-y)**2
        random = (p[None, :]-y[:, None])**2
        gain[idx] = random.mean(1)-correct
        scores.append((correct.mean(), random.mean()))
        order = rng.permuted(np.broadcast_to(p, (shuffles, len(p))), axis=1)
        shuffled += np.square(order-y).mean(1)
    loss, baseline = np.mean(scores, axis=0)
    ties = np.count_nonzero(shuffled/len(scores) <= loss+1.e-12)
    return dict(pairs=len(scores), lines=int(pooled.line.nunique()), cells_and_pairs=len(pooled),
                correct=float(loss), random=float(baseline), gain=float(baseline-loss),
                permutation_p=(1+int(ties))/(1+shuffles), permutations=shuffles,
                **_intervals(pooled, gain, draws))

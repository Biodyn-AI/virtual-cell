"""Issue protein forecasts with source-trained calibration and no recipient query labels."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
import torch
from xgboost import XGBRegressor

from scripts import protein1076_issue as old
from scripts.protein1107 import sha
from scripts.protein1116_prepare import PLAN, STUDIES
from scripts.repeat_percentile_projection import project
from scripts.repeat_percentile_score import percentile

PRIOR = old.net.prior.BASE / '2026-12-22-protein-1076'
HISTORY = '1f354a68e596777030ec055c2a45c3881d076cf930bf5b86e8a663a8d0b069a6'
NEURAL = ['all1076', 'old1076', 'cite1076', 'displaced1076', 'unadapted1076']
VIEWS = ['visible', 'local', 'full']


def direct(networks, paired, visible):
    """Match the two-seed 1076 reference-only adaptation within one receiving program."""
    ref = torch.as_tensor(paired, dtype=torch.float32)
    panel, lengths = old.graph.old.visible(ref, visible)
    forecasts = []
    for seed in old.net.SEEDS:
        variants = []
        for arm in old.ARMS:
            model, _ = old.graph.old.adapt(networks[seed, arm], ref, seed, False)
            variants.append(old.graph.old.predict(model, panel, ref, lengths))
        variants.append(old.graph.old.predict(networks[seed, 'all'], panel, ref, lengths))
        forecasts.append(variants)
    return np.mean(forecasts, axis=0).reshape(5, len(ref), 768, 6)


def local_methods(x, y, query, extra=True):
    """Estimate conditional marker ranks from the 128 paired examples alone."""
    distances = cdist(query, x, 'sqeuclidean')
    forecasts = {'ridge': Ridge(alpha=1.).fit(x, y).predict(query)}
    for k in (8, 24):
        radius = np.partition(distances, k - 1, axis=1)[:, k - 1]
        in_ball = distances <= radius[:, None]
        forecasts[f'knn{k}'] = (in_ball @ y) / in_ball.sum(1, keepdims=True)
    for gamma in (1, 4):
        gram = np.exp(-gamma * cdist(x, x, 'sqeuclidean'))
        coef = np.linalg.solve(gram + np.eye(len(x)), y - .5)
        forecasts[f'rbf{gamma}'] = .5 + np.exp(-gamma * distances) @ coef
    if extra:
        for cls, name in [(RandomForestRegressor, 'forest'), (ExtraTreesRegressor, 'extra')]:
            for leaf in (2, 8):
                model = cls(n_estimators=96, min_samples_leaf=leaf, random_state=1116, n_jobs=1)
                forecasts[name + str(leaf)] = model.fit(x, y).predict(query)
        forecasts['boost'] = XGBRegressor(n_estimators=60, max_depth=3, learning_rate=.05,
                                            n_jobs=1, random_state=1116).fit(x, y).predict(query)
    return forecasts


def design(ref, query, neural, extra):
    """The three nested views separate visible expression, local transfer and prior models."""
    if ref.shape != (128, 11) or query.shape[1] != 5 or neural.shape != (5, len(query), 6):
        raise ValueError('Wrong assay or reference split')
    joint = np.vstack([ref[:, :5], query])
    ranks = (rankdata(joint, axis=0) - .5) / len(joint)
    log = np.log1p(joint)
    tied = []
    for column in joint.T:
        _, index, multiplicity = np.unique(column, return_inverse=True, return_counts=True)
        tied.append(multiplicity[index])
    ties = np.column_stack(tied) / len(joint)
    z = (log - log.mean(0)) / np.maximum(.15, log.std(0))
    visible = np.column_stack((ranks, log, ties, log - log.mean(1, keepdims=True), z))[128:]
    x, q = ranks[:128], ranks[128:]
    y = percentile(ref[:, 5:])
    controls = local_methods(x, y, q, extra)
    # Context summarizes the receiving assay using paired references only.
    cov = ((x - x.mean(0)).T @ (y - .5) / len(x)).ravel()
    context = np.r_[y.std(0), (ref[:, 5:] == 0).mean(0), cov]
    radii = np.sort(cdist(q, x), axis=1)[:, [0, 7, 23]]
    smoothers = ('ridge', 'knn8', 'knn24', 'rbf1', 'rbf4')
    local = np.column_stack([visible, radii, np.broadcast_to(context, (len(q), len(context))),
                              *(controls[name] for name in smoothers)])
    return dict(visible=visible, local=local, full=np.column_stack([local, *neural]), controls=controls)


def training(history):
    sites = old.bank.source.site_map()
    reader = old.bank.base.reader()
    groups, truth, weights, residual = [], [], [], []
    features = {key: [] for key in VIEWS}
    for site, people in sites.items():
        ref, queries, ids = old.graph.old.previous.inputs(people)
        name = site + '.npz'
        with np.load(old.checked(PRIOR / 'profiles' / name, history['profiles'][name])) as f:
            np.testing.assert_array_equal(f['ids'], ids)
            np.testing.assert_array_equal(f['q'], np.vstack(queries))
            np.testing.assert_array_equal(f['ends'], np.cumsum(list(map(len, queries))))
            past = f['seeds'].mean(0)
        start = 0
        for person, paired, query in zip(people, ref, queries, strict=True):
            direct_est = past[:, start:start + len(query)]
            views = design(paired, query, direct_est, False)
            y = old.bank.base.targets(reader, sites, site, person)
            for key in VIEWS:
                features[key].append(views[key].astype(np.float32))
            truth.append(y)
            residual.append(y - direct_est[0])
            weights.append(np.full(len(query), 1 / (len(people) * len(query))))
            start += len(query)
        groups.append(dict(site=site, people=len(people), queries=start))
        print('Training source', site, start, flush=True)
    mass = np.concatenate(weights)
    return (groups, {key: np.vstack(features[key]) for key in VIEWS},
            np.vstack(truth), np.vstack(residual), mass / mass.mean())


def fit(out, history):
    groups, features, truth, residual, mass = training(history)
    if len(truth) != 107323 or sum(g['people'] for g in groups) != 140:
        raise ValueError('Historical panel changed')
    digests = {}
    for key in VIEWS:
        target = residual if key == 'full' else truth
        for j in range(6):
            name = f'{key}_{j}.ubj'
            model = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=.06,
                                 min_child_weight=128, reg_lambda=20, colsample_bytree=.8,
                                 n_jobs=1, random_state=1116, tree_method='hist')
            model.fit(features[key], target[:, j], sample_weight=mass)
            model.save_model(out / name)
            digests[name] = sha(out / name)
        print('Fitted', key, flush=True)
    old.write(out / 'trained.json', dict(history=HISTORY, groups=groups, files=digests))


def load_fits(out):
    manifest = old.read(out / 'trained.json')
    fits = {}
    for key in VIEWS:
        fits[key] = []
        for j in range(6):
            name = f'{key}_{j}.ubj'
            model = XGBRegressor(n_jobs=1)
            model.load_model(old.checked(out / name, manifest['files'][name]))
            fits[key].append(model)
    return fits


def predict(fits, ref, query, neural):
    views = design(ref, query, neural, True)
    fitted = {key: np.column_stack([model.predict(views[key]) for model in fits[key]])
              for key in VIEWS}
    forecasts = {'constant': np.full((len(query), 6), .5), **views['controls'],
                 **dict(zip(NEURAL, neural, strict=True)), 'source': fitted['visible'],
                 'local_transfer': fitted['local'], 'full_correction': neural[0] + fitted['full'],
                 'corrected1116': neural[0] + .5 * fitted['full']}
    return {name: project(values) for name, values in forecasts.items()}


def issue(out, history):
    audit = old.read(out / 'samples.json')
    if audit['plan'] != PLAN:
        raise ValueError('Changed acquisition')
    networks = old.networks(PRIOR, old.read(old.checked(PRIOR / 'trained.json', history['training'])))
    fits = load_fits(out)
    issued, names = {}, []
    with np.load(old.checked(out / 'visible.npz', audit['audit']['visible.npz'])) as visible:
        for site in STUDIES:
            for draw in range(4):
                keys = [site + str(i) for i in range(1, 4) if audit['audit'][site + str(i)]['draws'] > draw]
                if not keys:
                    continue
                refs = np.stack([visible[k + '_reference'][draw] for k in keys])
                queries = [visible[k + '_query'][draw] for k in keys]
                neural = direct(networks, refs, queries)
                for j, key in enumerate(keys):
                    methods = predict(fits, refs[j], queries[j], neural[:, j])
                    if not names:
                        names = list(methods)
                    if list(methods) != names:
                        raise ValueError('Rival field changed')
                    issued[f'{key}_{draw}'] = np.stack(list(methods.values()))
                print('Issued', site, draw, flush=True)
    path = out / 'predictions.npz'
    with path.open('xb') as f:
        np.savez(f, **issued)
    old.write(out / 'issued.json', dict(plan=PLAN, history=HISTORY, code=sha(Path(__file__)),
              training=sha(out / 'trained.json'), samples=sha(out / 'samples.json'),
              blocks=list(issued), names=names, predictions=sha(path)))


if __name__ == '__main__':
    torch.set_num_threads(1)
    old.checked(Path('docs/protein1116_plan.md'), PLAN)
    historical = old.read(old.checked(PRIOR / 'issued.json', HISTORY))
    {'fit': fit, 'issue': issue}[sys.argv[1]](Path(sys.argv[2]), historical)

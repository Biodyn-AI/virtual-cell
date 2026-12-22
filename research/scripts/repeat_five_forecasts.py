"""One five-input laboratory. Fit controls from the reference packets only."""
import numpy as np
import torch
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from scripts.repeat_percentile_projection import project
from scripts.repeat_percentile_score import percentile


CONVENTIONAL = ('constant', 'individual_ridge', 'pooled_ridge', 'extra_2', 'extra_8',
                'forest_2', 'forest_8', 'boost_3', 'boost_6')
METHODS = CONVENTIONAL+('direct_kernel', 'direct', 'start', 'light', 'heavy', 'permuted',
                        'seed_a', 'seed_b', 'conditioned')


@torch.inference_mode()
def neural(packet, nets, permutation):
    """The direct predictor never receives reference outcomes as features."""
    if set(packet) != {'x', 'y', 'query'} or len(nets) != 2:
        raise ValueError('Require exactly the reference, visible queries and two model pairs')
    ref, paired, query = [np.asarray(packet[k]) for k in ('x', 'y', 'query')]
    if (ref.shape != (128, 5) or paired.shape != (128, 6) or query.shape != (len(query), 5)
            or any(t.dtype.kind not in 'iu' or t.min() < 0 for t in (ref, paired, query))):
        raise ValueError('Invalid visible or reference counts')
    x = torch.tensor(np.vstack([ref, query]), dtype=torch.double)[None]
    y = torch.tensor(paired.copy(), dtype=torch.double)[None]
    reverse = torch.tensor(np.vstack([query, ref]), dtype=torch.double)[None]
    dummy = x.new_zeros((1, len(query), 6))
    direct, references, initial, full = [], [], [], []
    alternatives = {'light': [], 'heavy': [], 'permuted': []}
    for model, prior in nets:
        direct.append(prior(x, y)[0][0].numpy())
        references.append(prior(reverse, dummy)[0][0].numpy())
        corrected, start = model(x, y)
        full.append(corrected[0].numpy())
        initial.append(start[0].numpy())
        for key, penalty in [('light', .25), ('heavy', 4.), ('permuted', 1.)]:
            idx = permutation if key == 'permuted' else None
            alternatives[key].append(model(x, y, penalty=penalty, permutation=idx)[0][0].numpy())
    out = {k:np.mean(v, axis=0) for k,v in alternatives.items()}
    out.update(direct=np.mean(direct, 0), start=np.mean(initial, 0),
               seed_a=full[0], seed_b=full[1], conditioned=np.mean(full, 0))
    return out, np.mean(references, 0)


def kernel(x, error, q):
    """Solve once per site and predict queries in bounded blocks."""
    def similarity(a, b):
        gram = cdist(a, b, metric='sqeuclidean')
        gram /= -30.
        return np.exp(gram, out=gram)
    gram = similarity(x, x)
    gram.flat[::len(x)+1] += 4.
    coefs = solve(gram, error, assume_a='pos')
    return np.vstack([similarity(q[i:i+512], x) @ coefs for i in range(0, len(q), 512)])


def design(packet):
    x = np.vstack([packet['x'], packet['query']])
    mid = (rankdata(x, method='average', axis=0)-.5)/len(x)
    log = np.log1p(x.astype(float))
    # Fix summation order so reversing the query rows cannot perturb tree splits.
    ordered = np.sort(log, axis=0)
    z = (log-ordered.mean(0))/ordered.std(0).clip(.15)
    features = np.column_stack([log/2, z, (mid-.5)*np.sqrt(12)])
    return features[:128], features[128:], percentile(packet['y'])


def issue(cohort, nets, *, trees=192, rounds=200):
    rng = np.random.default_rng(36501)
    heads, reference = zip(*(neural(p, nets, rng.permutation(128)) for p in cohort))
    x, q, y = zip(*(design(p) for p in cohort))
    for head, a, b, counts in zip(heads, x, q, y, strict=True):
        head['constant'] = np.full((len(b), 6), .5)
        head['individual_ridge'] = Ridge(alpha=16.).fit(a, counts).predict(b)
    train, query, labels = map(np.vstack, (x, q, y))
    direct = np.vstack([v['direct'] for v in heads])
    pooled = {'direct_kernel':direct + kernel(train, labels-np.vstack(reference), query),
              'pooled_ridge':Ridge(alpha=16.).fit(train, labels).predict(query)}
    for label, factory in [('extra', ExtraTreesRegressor), ('forest', RandomForestRegressor)]:
        for leaf in (2, 8):
            reg = factory(n_estimators=trees, min_samples_leaf=leaf, max_features=.75,
                          random_state=365, n_jobs=1)
            pooled[f'{label}_{leaf}'] = reg.fit(train, labels).predict(query)
    for depth in (3, 6):
        columns = []
        for j in range(6):
            reg = XGBRegressor(tree_method='hist', max_depth=depth, max_bin=128,
                               n_estimators=rounds, learning_rate=.05, min_child_weight=5,
                               reg_lambda=4., colsample_bytree=.85, subsample=.85,
                               random_state=365+j, n_jobs=1)
            columns.append(reg.fit(train, labels[:, j]).predict(query))
        pooled[f'boost_{depth}'] = np.column_stack(columns)
    answers = []
    offset = 0
    for head, rows in zip(heads, q, strict=True):
        head.update({k:v[offset:offset+len(rows)] for k,v in pooled.items()})
        answers.append({k:project(head[k]) for k in METHODS})
        offset += len(rows)
    return answers

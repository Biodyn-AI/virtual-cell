"""Fixed, participant-local controls for the joint 64-category prediction task."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

from scripts.repeat_pattern_target import BITS, codes, normalize, product, thresholds


VIEWS = ('log', 'rank', 'clr')
FORESTS = {'extra': ExtraTreesClassifier, 'forest': RandomForestClassifier}
METHODS = [
    'local_empirical', 'local_independent', 'local_smoothed',
    *(f'local_neighbors_{view}_{k}' for view in VIEWS for k in (8, 32)),
    *(f'local_kernel_{view}' for view in VIEWS),
    'local_ridge_10', 'local_ridge_100', 'local_logit_8', 'local_logit_32',
    'local_bit_product', 'local_chain',
    *(f'local_{model}_{leaf}' for model in FORESTS for leaf in (2, 8)),
    'local_forest_smoothed', 'local_leaf', 'local_leaf_smoothed',
]


def views(x, query):
    """Estimate centering, scaling and tie-aware ranks on the references alone."""
    logged = np.log1p(np.vstack((x, query)).astype(float))
    ranks = np.empty_like(logged)
    for j, column in enumerate(logged.T):
        ref = np.sort(column[:len(x)])
        ranks[:, j] = (ref.searchsorted(column) + ref.searchsorted(column, 'right')) / (2*len(x))
    for values, floor in ((logged, .25), (ranks, .05), (logged - logged.mean(1, keepdims=True), .25)):
        ref = values[:len(x)]
        scaled = (values - ref.mean(0)) / np.maximum(floor, ref.std(0))
        yield scaled[:len(x)], scaled[len(x):]


def neighbors(train, query, labels):
    d2 = cdist(query, train, metric='sqeuclidean')
    boundaries = np.partition(d2, [7, 15, 31], axis=1)
    for k in (8, 32):
        radius = boundaries[:, [k-1]]
        inside, edge = d2 < radius, d2 == radius
        # Split the last votes evenly over tied neighbors instead of using row order.
        fraction = (k - inside.sum(1)) / edge.sum(1)
        yield ((inside + fraction[:, None]*edge) @ labels) / k
    # Conditional Gaussian kernel. A tied zero bandwidth selects exact matches.
    width = np.maximum(1e-12, boundaries[:, [15]])
    weight = np.exp(-(d2 - d2.min(1, keepdims=True)) / width)
    yield (weight @ labels) / weight.sum(1, keepdims=True)


def simplex(pred):
    """Project each indicator regression onto the simplex in squared-error distance."""
    values = np.sort(pred, axis=1)[:, ::-1]
    offset = (np.cumsum(values, axis=1) - 1) / np.arange(1, 65)
    return np.maximum(0., pred - offset.max(1, keepdims=True))


def categorical(model, train, code, query):
    pred = np.zeros((len(query), 64))
    if np.all(code == code[0]):
        pred[:, code[0]] = 1.
    else:
        model.fit(train, code)
        pred[:, model.classes_] = model.predict_proba(query)
    return pred


def conditional(train, query, bits, j, previous):
    """Evaluate one binary logistic conditional for every possible preceding pattern."""
    if bits[:, j].min() == bits[:, j].max():
        return np.full((len(query), 64), bits[0, j])
    # Let previously observed bits modulate each input's coefficient. Factor the
    # same design at inference so that no query-by-pattern feature tensor is needed.
    x = np.column_stack((np.ones(len(train)), train))
    past = np.column_stack((np.ones(len(bits)), 2*bits[:, previous] - 1))
    features = (x[:, :, None]*past[:, None, :]).reshape(len(x), -1)
    model = LogisticRegression(C=.125, max_iter=500).fit(features[:, 1:], bits[:, j])
    coef = np.r_[model.intercept_, model.coef_[0]].reshape(x.shape[1], past.shape[1])
    patterns = np.column_stack((np.ones(64), 2*BITS[:, previous] - 1))
    return expit((np.column_stack((np.ones(len(query)), query)) @ coef) @ patterns.T)


def logistic_bits(train, query, bits):
    independent = [conditional(train, query, bits, j, [])[:, 0] for j in range(6)]
    chains = []
    for order in (list(range(6)), list(reversed(range(6)))):
        joint = np.ones((len(query), 64))
        for i, j in enumerate(order):
            p = conditional(train, query, bits, j, order[:i]) if i else independent[j][:, None]
            joint *= np.where(BITS[:, j], p, 1-p)
        chains.append(joint)
    return product(np.column_stack(independent)), np.mean(chains, axis=0)


def leaf_histogram(train, y, labels, query):
    """Split using the continuous six counts, then count joint codes in each leaf."""
    model = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=4, max_features=.7,
                                n_jobs=1, random_state=221).fit(train, np.log1p(y.astype(float)))
    pred = np.zeros((len(query), 64))
    for tree in model.estimators_:
        bins = np.zeros((tree.tree_.node_count, 64))
        leaves = tree.apply(train)
        np.add.at(bins, leaves, labels)
        cells = tree.apply(query)
        pred += bins[cells] / np.bincount(leaves)[cells, None]
    return pred / len(model)


def smooth(joint):
    # Shrink one fifth toward a product of the tree's smoothed bit marginals.
    # Every pattern gets mass even if a particular bit was constant in the references.
    return .8*joint + .2*product((16*(joint @ BITS) + .5)/17)


@threadpool_limits.wrap(limits=1)
def predict(x, y, query):
    for a, shape in ((x, (128, 7)), (y, (128, 6)), (query, (768, 7))):
        if a.shape != shape or a.dtype.kind not in 'ui' or a.min() < 0:
            raise ValueError('Require raw counts on the 128-reference seven-input panel')
    code = codes(y, thresholds(y))
    labels = np.eye(64)[code]
    empirical = np.tile(labels.mean(0), (len(query), 1))
    field = dict(local_empirical=empirical, local_independent=product(empirical @ BITS),
                 local_smoothed=(128*empirical + 4/64)/132)
    designs = dict(zip(VIEWS, views(x, query), strict=True))
    for view, (train, test) in designs.items():
        near, broad, kernel = neighbors(train, test, labels)
        field[f'local_neighbors_{view}_8'] = near
        field[f'local_neighbors_{view}_32'] = broad
        field[f'local_kernel_{view}'] = kernel

    train, test = designs['log']
    for penalty in (10, 100):
        field[f'local_ridge_{penalty}'] = simplex(Ridge(alpha=penalty).fit(train, labels).predict(test))
    for c in (8, 32):
        model = LogisticRegression(C=c/100, max_iter=500)
        field[f'local_logit_{c}'] = categorical(model, train, code, test)
    field['local_bit_product'], field['local_chain'] = logistic_bits(train, test, BITS[code])
    trees = []
    for name, cls in FORESTS.items():
        for leaf in (2, 8):
            model = cls(n_estimators=128, min_samples_leaf=leaf, max_features=.7, n_jobs=1, random_state=221)
            pred = categorical(model, train, code, test)
            field[f'local_{name}_{leaf}'] = pred
            trees.append(pred)
    field['local_forest_smoothed'] = smooth(np.mean(trees, axis=0))
    field['local_leaf'] = leaf_histogram(train, y, labels, test)
    field['local_leaf_smoothed'] = smooth(field['local_leaf'])
    return {key: normalize(field[key]) for key in METHODS}

"""Study 755. Nested prediction using the disjoint study 754 reference views."""
from itertools import combinations
import json

import numpy as np

from scripts import systems_serum_split as split
from vhcell.systems_polysomes_context import calibrate, consensus, smooth_location, stack_matrix
from vhcell.systems_serum_posterior import EXPERTS, MODES, fit


def predict_split(raw, groups, held, q, blocks, mode):
    train = split.training(raw, groups, held, q)
    idx = train['indices']
    learner = fit(idx, groups[idx], train['x'], train['labels']['y'], blocks, mode)
    test = np.flatnonzero(np.isin(groups, held))
    features, forecasts, auxiliary = [], [], []
    for r in range(raw.shape[-1]):
        if mode == 'no_reference':
            pair = np.zeros((len(test), 6))
        else:
            query = split.query(raw[:, 0, :, r], groups, held, q)
            np.testing.assert_array_equal(query['indices'], test)
            pair = query['x']
        points, aux = learner(test, pair, r, diagnostics=True)
        features.append(pair)
        forecasts.append(points)
        auxiliary.append(aux)
    values = dict(zip(EXPERTS, np.stack(forecasts, axis=1).transpose(2, 0, 1), strict=True))
    saved = {k:np.stack([item[k] for item in auxiliary], axis=1) for k in auxiliary[0]}
    return dict(indices=test, features=np.stack(features, axis=1), values=values, **saved)


def combine(raw, groups, outer, q, cache, blocks, mode):
    """Fit a combiner on inner predictions that also exclude the outer group."""
    full = cache[outer,]
    test = full['indices']
    train = np.flatnonzero(groups != outer)
    y = np.full((len(train), raw.shape[-1]), np.nan)
    x = np.full((*y.shape, 6), np.nan)
    components = np.full((*y.shape, len(EXPERTS)), np.nan)
    for inner in range(4):
        if inner == outer:
            continue
        fold = cache[tuple(sorted((outer, inner)))]
        use = groups[fold['indices']] == inner
        validation = split.validation(raw, groups, outer, inner, q)
        rows = groups[train] == inner
        np.testing.assert_array_equal(train[rows], fold['indices'][use])
        np.testing.assert_array_equal(train[rows], validation['indices'])
        y[rows] = validation['y']
        x[rows] = fold['features'][use]
        components[rows] = np.stack([fold['values'][k][use] for k in EXPERTS], axis=2)
    if not all(np.isfinite(v).all() for v in (x, y, components)):
        raise ValueError('Missing inner forecasts')
    support = np.zeros(len(groups)) if mode == 'assay_alone' else blocks['source'][:, 0]
    location = smooth_location(x)
    query = np.stack([full['values'][k] for k in EXPERTS], axis=2)
    coefficients = dict(location=location.tolist())

    def calibrated(name, start):
        matrix = stack_matrix(components[:, :, start:], x, support[train], location)
        beta = calibrate(matrix, y)
        coefficients[name] = beta.tolist()
        return stack_matrix(query[:, :, start:], full['features'], support[test], location) @ beta

    output = {mode:calibrated('beta', 0)}
    if mode == 'posterior':
        output.update(full['values'])
        weights = consensus(components, y)
        coefficients['weights'] = weights.tolist()
        output['posterior_convex'] = query @ weights
        output['no_mixture'] = calibrated('without_mixture', 1)
    if mode == 'no_recovery':
        # These ordinary tree competitors see the same raw annotations and pair.
        for key in ('direct_median', 'direct_mean'):
            output['annotated_'+key] = full['values'][key]
    return output, coefficients


def run_mode(raw, groups, q, blocks, mode, dest, guard):
    if (mode not in MODES or any(len(b) != len(raw) for b in blocks.values())
            or set(blocks) != {'source', 'architecture', 'estradiol', 'degree', 'embedding'}):
        raise ValueError('Incomplete annotations or mode')
    dest.mkdir()
    cache = {}
    for size in (1, 2):
        for held in combinations(range(4), size):
            guard()
            packet = predict_split(raw, groups, held, q, blocks, mode)
            key = ''.join(map(str, held))
            diagnostics = {k:packet.pop(k) for k in ('nuisance', 'probability', 'quantiles')}
            np.savez_compressed(dest/(key+'.npz'), indices=packet['indices'],
                                **packet['values'], **diagnostics)
            cache[held] = packet
    predictions, diagnostics = {}, {}
    for outer in range(4):
        guard()
        values, diagnostics[outer] = combine(raw, groups, outer, q, cache, blocks, mode)
        for key, subset in values.items():
            if key not in predictions:
                predictions[key] = np.full((len(raw), raw.shape[-1]), np.nan)
            predictions[key][groups == outer] = subset
    if not all(np.isfinite(v).all() for v in predictions.values()):
        raise ValueError('Incomplete predictions')
    (dest/'coefficients.json').write_text(json.dumps(diagnostics, indent=2, allow_nan=False)+'\n')
    return predictions

"""Fit equal-context regressions and depth-weighted sister-culture forecasts."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from repeat_hek_doubling import excluded_context
from repeat_hek_sister_fraction import choose_posterior, count_posterior, reference_features


def historical_examples(packet):
    observed = packet['four_counts']
    reference = observed[:, 0]
    target_counts = observed[:, 1:].sum(axis=1)
    target = np.divide(target_counts[:, 1], target_counts[:, 0], where=target_counts[:, 0] > 0,
                       out=np.full(len(observed), np.nan))
    tree_prior = packet['four_priors'][:, 0]
    features = reference_features(packet['four_x'], tree_prior, packet['four_scale'], reference)
    eligible = (reference[:, 0] > 0) & np.isfinite(target)
    return reference, target, features, eligible


def local_models():
    return {
        'ridge': make_pipeline(StandardScaler(), Ridge(alpha=20)),
        'boost': HistGradientBoostingRegressor(loss='absolute_error', max_leaf_nodes=15,
            min_samples_leaf=24, max_iter=100, random_state=113, early_stopping=False),
        'extra_trees': ExtraTreesRegressor(n_estimators=64, min_samples_leaf=6, n_jobs=1,
                                          random_state=113),
    }


def fit_models(packet, *, folds=None):
    reference, target, features, eligible = historical_examples(packet)
    scale = packet['four_scale']
    fraction = np.divide(reference[:, 1], reference[:, 0], where=reference[:, 0] > 0,
                         out=packet['four_priors'][:, 0].copy())
    fitted = {}
    for fold in np.unique(packet['fold']) if folds is None else folds:
        for scope in ('Munich', 'SanDiego', 'pooled'):
            train = excluded_context(packet['genes'], packet['site'], packet['fold'], eligible, fold, scope)
            if not len(train):
                raise ValueError("Empty historical chromosome-excluded context")
            state = dict(train=train, posterior={}, models={})
            for i, name in enumerate(packet['prior_names']):
                prior = packet['four_priors'][train, i]
                state['posterior'][name] = choose_posterior(prior, reference[train], target[train])
            prior = packet['four_priors'][train, 0]
            state['uncapped'] = choose_posterior(prior, reference[train], target[train], uncapped=True)
            weights = np.linspace(0, 1, 21)
            loss = [np.mean(abs(w*fraction[train]+(1-w)*prior-target[train])) for w in weights]
            state['weight'] = float(weights[int(np.argmin(loss))])
            for mode in ('direct', 'residual'):
                y = target if mode == 'direct' else target-fraction
                state['models'][mode] = {n: m.fit(features[train], y[train]/scale[train])
                                          for n, m in local_models().items()}
            fitted[int(fold), scope] = state
    return fitted


def predict_models(packet, stage, reference, fitted):
    """Only the designated reference is passed in. The siblings' outcomes are unavailable."""
    if stage not in ('four', 'eight'):
        raise ValueError("Unknown observation time")
    priors = packet[stage+'_priors']
    prior, scale = priors[:, 0], packet[stage+'_scale']
    fraction = np.divide(reference[:, 1], reference[:, 0], where=reference[:, 0] > 0, out=prior.copy())
    x = reference_features(packet[stage+'_x'], prior, scale, reference)
    fields = {'earlier/'+n: priors[:, j] for j, n in enumerate(packet['prior_names'])}
    fields['reference'] = fraction
    for i in range(1, 10):
        fields[f'reference_weight/{i}/10'] = (i*fraction+(10-i)*prior)/10
    for (fold, scope), state in fitted.items():
        use = packet['fold'] == fold
        prefix = 'pooled' if scope == 'pooled' else 'local'
        if scope != 'pooled':
            use &= packet['site'] == scope
        def assign(name, values):
            fields.setdefault(prefix+'/'+name, np.full(len(prior), np.nan))[use] = np.clip(values, 0, 1)
        for j, name in enumerate(packet['prior_names']):
            assign('posterior/'+name, count_posterior(priors[use, j], reference[use],
                                                      *state['posterior'][name]))
        assign('uncapped', count_posterior(prior[use], reference[use], *state['uncapped']))
        assign('constant_weight', state['weight']*fraction[use]+(1-state['weight'])*prior[use])
        for mode, models in state['models'].items():
            anchor = fraction[use] if mode == 'residual' else 0
            for name, model in models.items():
                assign(name+'/'+mode, anchor+scale[use]*model.predict(x[use]))
    if any(not np.isfinite(values).all() for values in fields.values()):
        raise ValueError("Incomplete conditional forecast")
    return fields

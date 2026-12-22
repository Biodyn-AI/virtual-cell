"""Weight historical errors using only the seven visible marker distributions."""
import numpy as np

from scripts.repeat_surface_fusion import combine, simplex


EXPERTS = {
    'full': ['channel', 'combined', 'kumo', 'sparse', 'observed', 'tabdpt', 'forest_shared_8',
             'continued_refit', 'pooled', 'channel_conditional', 'local', 'smoothed', 'agreement', 'kernel'],
    'short': ['auxiliary', 'anchored', 'shape', 'observed', 'reliability', 'starting_short', 'stack',
              'kumo', 'forest_shared_2', 'neighbor_local', 'soft', 'hard', 'capture_stress', 'mentor'],
}
SITES = {'Stanford': 19, 'Berlin': 17, 'Miami': 18, 'Melbourne': 30}


def profile(x, query):
    """Summarize absolute abundance and co-variation before and after depth correction."""
    if (x.shape not in ((16, 7), (128, 7)) or query.shape != (768, 7)
            or any(t.dtype.kind not in 'ui' or t.min() < 0 for t in (x, query))):
        raise ValueError('Require a single valid visible-count packet')
    logged = np.log1p(np.vstack((x, query)).astype(float))
    centered = logged - logged.mean(0)
    residual = centered - np.median(centered, axis=1, keepdims=True)

    def correlation(values):
        dif = values - values.mean(0)
        norm = dif / np.linalg.norm(dif, axis=0).clip(1e-8)
        return (norm.T @ norm)[np.triu_indices(7, k=1)]

    return np.r_[logged.mean(0), logged.std(0), (logged == 0).mean(0),
                 correlation(logged), correlation(residual)]


def similarity(visible, profiles):
    """A fixed floor returns the prior of equal study mass outside historical support."""
    scale = np.vstack(profiles).std(0).clip(.12)
    distance = np.array([np.mean(((p - visible) / scale)**2) for p in profiles])
    mass = .06 + np.exp(-distance / .8)
    return mass / mass.sum()


def weights(grams, mass):
    """Shrink each marker toward the shared risk, with a small penalty for concentration."""
    if (grams.shape != (4, 6, 14, 14) or mass.shape != (4,) or mass.min() < 0
            or not np.isclose(mass.sum(), 1.) or not np.isfinite(grams).all()):
        raise ValueError('Expected normalized masses and complete historical losses')
    # Give each study a comparable influence even if its raw count scale was large.
    risk = grams / grams.diagonal(axis1=-2, axis2=-1).mean((1, 2))[:, None, None, None].clip(1e-8)
    pooled = np.einsum('s,sijk->ijk', mass, risk)
    target = .6 * pooled.mean(0) + .4 * pooled
    return np.stack([simplex(g + .0007 * np.eye(14)) for g in target])


def load(spec, budget):
    if (budget not in EXPERTS or budget != spec['budget'] or spec['experts'] != EXPERTS[budget]
            or {k: len(v) for k, v in spec['sites'].items()} != SITES):
        raise ValueError('Historical forecast set differs')
    groups = [spec['sites'][site] for site in SITES]
    profiles = [np.array([r['profile'] for r in rows]) for rows in groups]
    if any(p.shape != (n, 63) or not np.isfinite(p).all()
           for n, p in zip(SITES.values(), profiles, strict=True)):
        raise ValueError('Expected finite visible summaries')
    grams = np.stack([np.mean([r['gram'] for r in rows], axis=0) for rows in groups])
    fixed = weights(grams, np.full(4, .25))
    return dict(budget=budget, profiles=profiles, grams=grams, fixed=fixed)


def predict(state, x, query, field):
    budget = state['budget']
    if len(x) != {'full': 128, 'short': 16}[budget]:
        raise ValueError('Different reference count')
    mass = similarity(profile(x, query), state['profiles'])
    matched = weights(state['grams'], mass)
    cdf = np.stack([field[k] for k in EXPERTS[budget]])
    forecasts = {k: combine(cdf, w).clip(0, 1).astype(np.float32)
                 for k, w in [('balanced', state['fixed']), ('matched', matched)]}
    return forecasts, dict(studies=list(SITES), mass=mass.tolist(), weights=matched.tolist())

"""Learn sample-specific rank corrections using only visible specimen statistics."""
import numpy as np
from scipy.stats import rankdata


def design(x, direct, sorted_prediction):
    """Summarize one specimen without using the six unknown markers."""
    if (x.ndim != 2 or x.shape[1] != 6 or not len(x)
            or direct.shape != x.shape or sorted_prediction.shape != x.shape
            or not np.isfinite([x, direct, sorted_prediction]).all() or x.min() < 0):
        raise ValueError('Require matching measured and predicted panels')
    rank = rankdata(x, axis=0)
    rank -= rank.mean(0)
    rank /= np.maximum(1., np.linalg.norm(rank, axis=0))
    correlations = (rank.T @ rank)[np.triu_indices(6, 1)]
    total = np.log1p(x.sum(1))
    return np.r_[(x == 0).mean(), np.log1p(x.astype(float)).std(0), (x > 0).mean(0),
                 correlations, total.mean(), total.std(), direct.std(0), sorted_prediction.std(0)]


def moments(direct, sorted_prediction, truth):
    """Sufficient statistics for quadratic loss by specimen, marker and direction."""
    if direct.ndim != 3 or direct.shape != truth.shape or direct.shape != sorted_prediction.shape:
        raise ValueError('Unmatched calibration blocks')
    delta = np.stack((direct-.5, sorted_prediction-direct), axis=-1)
    n = direct.shape[1]
    gram = np.einsum('bcmi,bcmj->bmij', delta, delta) / n
    rhs = np.einsum('bcmi,bcm->bmi', delta, truth-direct) / n
    return gram, rhs


def _inputs(model, z):
    if model['mode'] == 'intercept':
        return np.ones((len(z), 1))
    centered = ((z-model['mean'])/model['sd']).clip(-3, 3)
    return np.column_stack((np.ones(len(z)), centered))


def fit(z, gram, rhs, mass, mode, penalty):
    """Assemble normal equations over specimens without storing a design row per cell."""
    if (mode not in ('adaptive', 'intercept', 'scale') or penalty <= 0 or len(z) != len(mass)
            or mass.min() < 0 or not mass.sum() or not np.isfinite(z).all()):
        raise ValueError('Invalid correction or fit weights')
    w = mass/mass.sum()
    mean = w @ z
    sd = np.sqrt(w @ (z-mean)**2)
    model = dict(mode=mode, penalty=penalty, mean=mean, sd=np.where(sd < 1.e-10, 1., sd))
    features = _inputs(model, z)
    d = 1 if mode == 'scale' else 2
    size = d * features.shape[1]
    weights = []
    for m in range(6):
        lhs = np.block([[features.T @ ((w*gram[:, m, i, j])[:, None]*features)
                         for j in range(d)] for i in range(d)])
        target = (rhs[:, m, :d].T @ (w[:, None]*features)).ravel()
        beta = np.linalg.solve(lhs+penalty*np.eye(size), target)
        weights.append(beta.reshape(d, -1))
    model['weights'] = np.stack(weights)
    return model


def coefficients(model, z):
    return np.einsum('bf,mdf->bmd', _inputs(model, z), model['weights'])


def predict(model, x, direct, sorted_prediction):
    z = design(x, direct, sorted_prediction)
    a = coefficients(model, z[None])[0]
    p = direct+a[:, 0]*(direct-.5)
    if a.shape[1] == 2:
        p = p+a[:, 1]*(sorted_prediction-direct)
    return p.clip(0, 1)


def choose(z, gram, rhs, mass, study, mode):
    """Select by pre-clipping loss relative to the original direct model."""
    loss = {}
    if len(np.unique(study)) < 2:
        raise ValueError('At least two independent training groups are required')
    for penalty in (.1, .01, .001, .0001):
        delta = np.empty((len(z), 6))
        for key in np.unique(study):
            hold = study == key
            model = fit(z[~hold], gram[~hold], rhs[~hold], mass[~hold], mode, penalty)
            a = coefficients(model, z[hold])
            d = a.shape[-1]
            quadratic = np.einsum('bmi,bmij,bmj->bm', a, gram[hold, :, :d, :d], a)
            delta[hold] = quadratic - 2*(a*rhs[hold, :, :d]).sum(2)
        loss[penalty] = float(np.average(delta.mean(1), weights=mass))
    selected = min(loss, key=loss.get)
    return fit(z, gram, rhs, mass, mode, selected), loss

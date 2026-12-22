"""Fit all cumulative count thresholds using a shared bound on logistic curvature."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
from scipy.stats import rankdata

from scripts import repeat_five_transfer_gate as gate
from scripts.repeat_five_component import project
from scripts.repeat_five_tangent import coordinates
from scripts.repeat_surface_score import GRID


MODES = ('joint', 'one', 'least', 'pooled', 'rotated', 'weak', 'strong')
METHODS = ('logit_source', 'logit_one', 'logit_least', 'logit_pooled',
           'logit_rotated', 'logit_weak', 'logit_strong', 'logit_joint')


def design(x, encoded, count):
    """Support rows precede query rows. Only the support fixes the centering mean."""
    log = np.log1p(x.astype(float))
    z = (log-log.mean(1, keepdims=True))/log.std(1, keepdims=True, ddof=1).clip(.15)
    low = rankdata(x, axis=1, method='min')-1.
    high = rankdata(x, axis=1, method='max')
    raw = np.concatenate((z, (low+high)/x.shape[1]-1., (high-low)/x.shape[1]), axis=2)
    vectors = np.column_stack((coordinates(raw, count), coordinates(encoded, count)))
    ids = np.r_[np.repeat(np.arange(len(x)), count),
                np.repeat(np.arange(len(x)), x.shape[1]-count)]
    base = np.column_stack((vectors/np.sqrt(2.), np.sqrt(.05)*np.eye(len(x))[ids]))
    return np.column_stack((base-base[:len(x)*count].mean(axis=0), np.ones(len(base))))


def least_squares(rows, target):
    support = rows[:len(target)]
    system = support.T @ support + .75*np.eye(rows.shape[1])
    system[-1, -1] -= .75
    rhs = support.T @ target
    coef = cho_solve(cho_factor(system), rhs)
    return rows[len(target):] @ coef, float(np.max(np.abs(system @ coef-rhs)))


def iterate(rows, target, penalty):
    """Use exactly 16 steps, keeping the first as a control. No early stopping."""
    n = len(target)
    support = rows[:n]
    weight = np.full((rows.shape[1], 1), penalty)
    weight[-1] = 0.
    # The Hessian of any binary log loss is bounded by the same matrix.
    # Reuse its factorization even for thresholds seen in every training cell.
    system = .25*(support.T @ support) + np.diag(weight.ravel())
    factor = cho_factor(system)
    coef = np.zeros((len(weight), target.shape[1]))
    mass = target.sum(axis=0)
    coef[-1] = np.log((mass+.5)/(n-mass+.5))
    logits = support @ coef
    sign = 1.-2.*target
    previous = np.logaddexp(0., sign*logits).sum(axis=0)
    gap = 0.
    for step in range(16):
        gradient = support.T @ (target-expit(logits))-weight*coef
        change = cho_solve(factor, gradient)
        gap = max(gap, float(np.max(np.abs(system @ change-gradient))))
        coef += change
        logits = support @ coef
        objective = (np.logaddexp(0., sign*logits).sum(axis=0)
                     + .5*(weight*coef**2).sum(axis=0))
        if not np.all(objective <= previous + 1.e-9):
            raise ArithmeticError('Logistic objective increased')
        previous = objective
        if step == 0:
            first = expit(rows[n:] @ coef)
    return first, expit(rows[n:] @ coef), gap


def predict(x, encoded, y):
    people, count, _ = y.shape
    if (not people or not count or y.shape[2] != 6 or x.shape != (people, x.shape[1], 5)
            or x.shape[1] <= count or encoded.shape != (*x.shape[:2], 64)
            or not all(np.isfinite(a).all() for a in (x, encoded, y))
            or x.min() < 0 or y.min() < 0):
        raise ValueError('Require complete visible profiles, network features and retained counts')
    rows = design(x, encoded, count)
    target = (y[..., None] <= GRID[:-1]).astype(float).reshape(people*count, -1)
    results = {}
    results['least'], gap = least_squares(rows, target)
    for mode in ('joint', 'pooled', 'rotated', 'weak', 'strong'):
        matrix, labels = rows, target
        if mode == 'pooled':
            matrix = np.column_stack((rows[:, :-people-1], rows[:, -1]))
        if mode == 'rotated':
            labels = np.roll(target.reshape(people, count, -1), 1, axis=1).reshape(target.shape)
        penalty = .1875*{'weak': .25, 'strong': 4.}.get(mode, 1.)
        first, results[mode], error = iterate(matrix, labels, penalty)
        if mode == 'joint':
            results['one'] = first
        gap = max(gap, error)
    if gap >= 1.e-9:
        raise ArithmeticError('Unverified linear system')
    forecasts = []
    for mode in MODES:
        curve, error = project(results[mode].reshape(-1, 64))
        forecasts.append(curve.reshape(people, x.shape[1]-count, 6, 64))
        gap = max(gap, error)
    return np.stack(forecasts, axis=1), gap


def refit(training, query, labels, inner, outer, expected):
    """Check all four original inputs before replacing the second predictor."""
    weights, gap = gate.fit(training, labels)
    np.testing.assert_array_equal(gate.predict(query, weights)[:, -1], expected)
    p, q = training.copy(), query.copy()
    parameters = {}
    predictions = {'source': outer[:, 0]}
    for i, mode in enumerate(MODES):
        p[:, 1], q[:, 1] = inner[:, i], outer[:, i]
        parameters[mode], error = gate.fit(p, labels)
        predictions[mode] = gate.predict(q, parameters[mode])[:, -1]
        gap = max(gap, error)
    curves = np.stack([predictions[name.removeprefix('logit_')] for name in METHODS], 1)
    return curves, parameters, gap

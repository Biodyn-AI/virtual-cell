"""Cross-fitted protein mixtures with a penalty for variable participant effects."""
import numpy as np

from scripts.repeat_five_gating import WIDTH, valid
from scripts.repeat_five_simplex import simplex
from scripts.repeat_surface_score import GRID

METHODS = ('weights_shared', 'weights_unpenalized_cov', 'weights_strong', 'weights_rotated',
           'weights_total', 'weights_four', 'weights_uniform', 'weights_joint')
INPUTS = ('adapted', 'kernel', 'tree', 'neural', 'external', 'ellipsoid',
          'adapted_local', 'adapted_pooled', 'kernel_learned', 'kernel_pooled')


def products(x, y):
    """Residual products for each person and marker before and after block centering."""
    n = len(y)
    if (n < 2 or x.shape != (n, 10, 96, 6, 64) or y.shape != (n, 96, 6)
            or not np.isfinite(y).all() or y.min() < 0 or not valid(x)):
        raise ValueError('Require 10 inner forecasts on three complete paired blocks')
    plain = np.empty((n, 6, 10, 10))
    centered = np.empty_like(plain)
    for i in range(n):
        truth = y[i, ..., None] <= GRID[:-1]
        errors = (x[i]-truth)*np.sqrt(WIDTH/96)
        matrix = errors.transpose(2, 0, 1, 3).reshape(6, 10, 3, 32, 64)
        for target in (plain, centered):
            rows = matrix.reshape(6, 10, -1)
            target[i] = rows @ rows.transpose(0, 2, 1)
            if target is plain:
                matrix = matrix-matrix.mean(3, keepdims=True)
    return plain, centered


def solve(grams, anchor, scale):
    """The penalty sees only directions that move the estimate away from its anchor."""
    k = len(anchor)
    mean = grams.mean(0)
    d = max(mean.diagonal().mean()-mean.mean(), 1.e-6)
    gradient = 2*(grams @ anchor)
    penalty = .05*d*np.eye(k) + scale*np.cov(gradient.T)/(len(grams)*d)
    # On the simplex, transform @ w is exactly w - anchor. The final constant
    # gives a positive definite cost even with predictions equal to the truth.
    transform = np.eye(k)-anchor[:, None]
    quadratic = mean + transform.T @ penalty @ transform + 1.e-6
    return simplex((quadratic+quadratic.T)/2)


def forecasts(x, query, y):
    if query.shape != (len(y), 10, 32, 6, 64) or not valid(query):
        raise ValueError('Require the 10 outer forecasts in their original order')
    plain, centered = products(x, y)
    joint = (plain+centered)/2
    weights = np.zeros((8, 6, 10))
    largest = 0.
    for grams, k, modes in ((joint, 10, (1, 2, 6, 7)), (plain, 10, (4,)), (joint, 4, (5,))):
        uniform = np.full(k, 1./k)
        rows = grams[:, :, :k, :k]
        shared, gap = solve(rows.mean(1), uniform, 0.)
        largest = max(largest, gap)
        if grams is joint and k == 10:
            weights[0] = shared
        for index in modes:
            prior = uniform if index == 6 else shared
            scale = {1:0., 2:4.}.get(index, 1.)
            for j in range(6):
                weights[index, j, :k], gap = solve(rows[:, j], prior, scale)
                largest = max(largest, gap)
    weights[3] = np.roll(weights[7], 1, axis=0)
    curves = np.einsum('amk,bkcmg->bacmg', weights, query)
    if not valid(curves):
        raise ArithmeticError('Invalid weighted cumulative probabilities')
    return curves.clip(0., 1.), weights, largest

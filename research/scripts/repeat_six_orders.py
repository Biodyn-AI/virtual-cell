"""Blend three six-bit forecasts separately for singleton, pair and higher contrasts."""
import numpy as np

from scripts.repeat_pattern_baselines import simplex
from scripts.repeat_pattern_components import ORDERS, PARITY


BLOCKS = (ORDERS == 1, ORDERS == 2, ORDERS >= 3)
PRIOR = np.array([.5, .5, 0.])


def _probabilities(experts):
    p = np.asarray(experts, dtype=float)
    if p.ndim != 3 or p.shape[0] != 3 or p.shape[1] == 0 or p.shape[2] != 64:
        raise ValueError('Expected three forecasts for the same cells and 64 patterns')
    mass = p.sum(axis=2, keepdims=True)
    if not (p.min() >= 0 and np.abs(mass-1).max() <= 1e-5):
        raise ValueError('Invalid expert probabilities')
    return p / mass


def gram(experts, codes):
    """Return three error Grams whose sum is the ordinary mean Brier Gram."""
    p = _probabilities(experts)
    codes = np.asarray(codes)
    if (codes.shape != (p.shape[1],) or codes.dtype.kind not in 'iu'
            or codes.min() < 0 or codes.max() >= 64):
        raise ValueError('Expected one integer code in [0, 63] per cell')
    # Each parity column has norm 8. The constant contrast has zero residual.
    error = (p @ PARITY - PARITY[codes]) / 8
    blocks = []
    for selected in BLOCKS:
        flat = error[:, :, selected].reshape(3, -1)
        blocks.append(flat @ flat.T / len(codes))
    return np.stack(blocks)


def _solve(matrix, strength):
    """Minimize on the triangle by checking its interior, edges and vertices."""
    vertices = np.eye(3)
    candidates = [PRIOR, *vertices]
    hessian = matrix + strength*vertices
    for face in ([0, 1, 2], [0, 1], [1, 2], [0, 2]):
        origin = vertices[face[0]]
        axes = vertices[face[1:]] - origin
        # A zero penalty and duplicate forecasts can give a singular system.
        rhs = axes @ (strength*PRIOR - hessian @ origin)
        step = np.linalg.lstsq(axes @ hessian @ axes.T, rhs, rcond=None)[0]
        w = origin + step @ axes
        if w.min() >= 0:
            candidates.append(w)
    return min(candidates, key=lambda w: w @ matrix @ w + strength*np.sum((w-PRIOR)**2))


def fit(grams, strength, *, pooled=False):
    """Penalize distance from the equal neural blend once per block in total loss units."""
    g = np.asarray(grams, dtype=float)
    if (g.shape != (3, 3, 3) or not np.isfinite(g).all()
            or not np.allclose(g, g.transpose(0, 2, 1), atol=1e-10, rtol=0.)
            or np.linalg.eigvalsh(g).min() < -1e-10):
        raise ValueError('Expected three symmetric positive semidefinite Grams')
    if not np.isscalar(strength) or not np.isfinite(strength) or strength < 0:
        raise ValueError('Expected a finite nonnegative penalty')
    if pooled:
        # The same weights pay all three penalties, even when tied.
        return np.tile(_solve(g.sum(0), 3*strength), (3, 1))
    return np.stack([_solve(block, strength) for block in g])


def predict(experts, weights):
    """Invert the mixed Walsh contrasts and project onto the probability simplex."""
    p = _probabilities(experts)
    w = np.asarray(weights, dtype=float)
    if w.shape != (3, 3) or not (w.min() >= 0 and np.abs(w.sum(1)-1).max() <= 1e-10):
        raise ValueError('Require three nonnegative weight rows of unit mass')
    coefficients = p @ PARITY
    mixed = np.ones(p.shape[1:])  # Constant contrast is the total probability.
    for selected, row in zip(BLOCKS, w, strict=True):
        mixed[:, selected] = np.einsum('e,enc->nc', row, coefficients[:, :, selected])
    return simplex(mixed @ PARITY.T / 64)

"""Convert earlier joint forecasts to count distributions with the same threshold."""
import numpy as np
from scripts.repeat_five_copula import distribution
from scripts.repeat_pattern_target import BITS, thresholds
from scripts.repeat_surface_network import GRID


def threshold_indices(reference):
    return np.searchsorted(GRID[:-1], thresholds(reference))


def marginalize(p):
    """Sum the 32 low codes per marker and verify using the opposite codes."""
    if (p.ndim != 3 or p.shape[-1] != 64 or not p.size
            or not (0 <= p.min() <= p.max() <= 1 + 2e-12)):
        raise ValueError('invalid pattern probabilities')
    mass = p.sum(axis=2, keepdims=True, dtype=np.float64)
    if np.max(abs(mass - 1)) > 2e-11:
        raise ValueError('pattern probabilities do not sum to one')
    normalized = p / mass
    low = normalized @ (1 - BITS)
    gap = 0.
    for marker in range(6):
        high = normalized.reshape(*p.shape[:2], -1, 2, 2**marker)[..., 1, :].sum(axis=(-1, -2))
        gap = max(gap, float(np.max(abs(low[:, :, marker] - (1 - high)))))
    if gap > 1e-10:
        raise ValueError('pattern marginal discrepancy')
    return np.clip(low, 0, 1), gap


def conditional_shape(ranks, levels):
    """Retain a little empirical support even when a normal tail rounds to zero."""
    return .999 * distribution(ranks, levels) + .001 * levels


def literal(low, shape, j):
    """Reweight discrete masses on both sides, including the last tail."""
    levels = np.broadcast_to(shape, low.shape + (64,))
    masses = np.diff(levels, axis=-1, prepend=0., append=1.)
    left, right = masses[:, :, :j+1], masses[:, :, j+1:]
    left *= low[:, :, None] / left.sum(2, keepdims=True)
    right *= (1 - low[:, :, None]) / right.sum(2, keepdims=True)
    recovered = np.cumsum(masses, axis=-1)
    if np.max(abs(recovered[:, :, -1] - 1)) > 1e-10:
        raise ValueError('incomplete probability support')
    return recovered[:, :, :-1]


def cumulative(low, shape, j):
    """Preserve the predicted probability of a count at most the cutoff."""
    if (low.ndim != 2 or not (0 <= low.min() <= low.max() <= 1)
            or shape.shape not in ((64,), low.shape + (64,))
            or not (0 < shape.min() <= shape.max() < 1)
            or np.min(np.diff(shape, axis=-1)) < -1e-12 or not 0 <= j < 64):
        raise ValueError('invalid anchor or count distribution')
    left = shape[..., j:j+1]
    anchor = low[:, :, None]
    values = np.empty(low.shape + (64,))
    values[:, :, :j] = anchor * (shape[..., :j] / left)
    values[:, :, j] = low
    values[:, :, j+1:] = anchor + (1 - anchor) * ((shape[..., j+1:] - left) / (1 - left))
    return values


def verify(low, shape, j, values):
    if (values.shape != low.shape + (64,)
            or not (-1e-12 <= values.min() <= values.max() <= 1 + 1e-12)
            or np.min(np.diff(values, axis=-1)) < -1e-12):
        raise ValueError('invalid predicted count distribution')
    sample = [0, low.shape[1] // 2, low.shape[1] - 1]
    selected = shape if shape.ndim == 1 else shape[:, sample]
    oracle = literal(low[:, sample], selected, j)
    gap = max(np.max(abs(values[:, :, j] - low)), np.max(abs(values[:, sample] - oracle)))
    if gap > 1e-10:
        raise ValueError('anchor or cumulative probability mismatch')
    return float(gap)

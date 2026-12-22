"""Measure the study 542 error gap and test change of calibration on retained rows."""
import numpy as np

from scripts import repeat_five_gating as gate
from scripts.repeat_five_component import project
from scripts.repeat_surface_score import GRID, WIDTHS

METHODS = ('gate_offset', 'gate_slope', 'gate_both', 'equal_offset', 'equal_slope', 'equal_both')
PARTS = ('total', 'mean', 'centered')
COMPONENTS = ('grid', 'retrieval', 'tree', 'neural')


def retained(y, order, held):
    """Match the 542 inner packets, each predicting one retained block at a time."""
    n = len(y)
    if (held not in range(4) or y.shape != (n, 128, 6) or order.shape != (4, n, 32)
            or order.dtype.kind not in 'ui'
            or not np.all(np.sort(order.transpose(1, 0, 2).reshape(n, 128)) == np.arange(128))):
        raise ValueError('Require a full four-block partition')
    index = np.delete(order, held, axis=0).transpose(1, 0, 2)
    result = y[np.arange(n)[:, None, None], index]
    if not np.isfinite(result).all() or result.min() < 0:
        raise ValueError('Invalid retained response')
    return result


def calibrate(p, y):
    """Fit each model separately, before applying any learned four-model weights."""
    n = len(y)
    if (not n or y.shape != (n, 3, 32, 6) or p.shape != (n, 3, 4, 32, 6, 64)
            or not gate.valid(p) or not np.isfinite(y).all() or y.min() < 0):
        raise ValueError('Require three inner blocks of four forecasts and 96 paired labels')
    target = y[..., None] <= GRID[:-1]
    offset = np.empty((4, 6, 64))
    change = np.zeros((4, 6))
    for k in range(4):
        forecast = p[:, :, k]
        residual = target-forecast
        offset[k] = .5*residual.mean((0, 1, 2))
        centered = forecast-forecast.mean(2, keepdims=True)
        a = ((centered**2)@gate.WIDTH).mean((0, 1, 2))
        b = ((centered*residual)@gate.WIDTH).mean((0, 1, 2))
        np.divide(b, 2*a, out=change[k], where=a >= 1e-6)
    return offset, change.clip(-1., 1.)


def weights(p, scale, joint):
    """Use the learned 542 memberships unchanged, even for corrected forecasts."""
    if p.shape != (4, 32, 6, 64) or scale.shape != (6, 3) or joint.shape != (6, 4, 4):
        raise ValueError('Expected the four original forecasts, scales and weights')
    distance = gate.distances(p.transpose(1, 2, 0, 3))
    uv = gate.coordinates(distance, scale)
    w = np.einsum('cmk,mki->cmi', gate.memberships(uv, 'joint'), joint)
    if not np.max(abs(w.sum(-1)-1)) < 1.e-11 or w.min() < 0.:
        raise ArithmeticError('Invalid mixture weights')
    return w


def adjust(p, w, offset, change):
    """Project after mixing. Each person's prediction uses only its current 32 profiles."""
    if (p.shape != (4, 32, 6, 64) or w.shape != (32, 6, 4)
            or offset.shape != (4, 6, 64) or change.shape != (4, 6)):
        raise ValueError('Misaligned calibration shapes')
    slopes = change[:, None, :, None]*(p-p.mean(1, keepdims=True))
    offsets = offset[:, None]
    altered = [p+offsets, p+slopes, p+offsets+slopes]
    raw = np.stack([np.einsum('cmk,kcmt->cmt', w, v) for v in altered]
                   + [v.mean(0) for v in altered])
    fitted, error = project(raw.reshape(-1, 64))
    return fitted.reshape(raw.shape), error


def losses(p, y):
    """Absolute integrated losses, with separate mean and centered parts per marker."""
    if p.shape != (len(p), 32, 6, 64) or y.shape != (32, 6):
        raise ValueError('Require one participant block')
    error = p-(y[..., None] <= GRID[:-1])
    mean = error.mean(1)
    centered = error-mean[:, None]
    return np.stack(((error**2@WIDTHS).mean(1), mean**2@WIDTHS,
                     (centered**2@WIDTHS).mean(1)), axis=1)


def allocate(p, w, rival, y):
    """An additive accounting of rival loss minus nominee loss, indexed by part, marker, model."""
    if p.shape != (4, 32, 6, 64) or w.shape != (32, 6, 4) or rival.shape != p.shape[1:]:
        raise ValueError('Require one block in the original component order')
    direction = (p-rival)*w.transpose(2, 0, 1)[..., None]
    candidate = np.einsum('cmk,kcmt->cmt', w, p)
    factor = 2.*(y[..., None] <= GRID[:-1])-candidate-rival
    total = ((direction*factor)@WIDTHS).mean(1)
    mean = (direction.mean(1)*factor.mean(0))@WIDTHS
    centered = ((direction-direction.mean(1, keepdims=True))*(factor-factor.mean(0))@WIDTHS).mean(1)
    return np.stack([total, mean, centered]).transpose(0, 2, 1)


def hindsight(p, y):
    """In-sample gains only. Return no deployable parameters or fitted probabilities."""
    n = len(y)
    if not n or p.shape != (n, 4, 32, 6, 64) or y.shape != p.shape[:-1]:
        raise ValueError('Expected one entire historical cohort with all four outer blocks')
    residual = (y[..., None] <= GRID[:-1])-p
    delta = residual.mean((0, 1, 2))
    centered = p-p.mean(2, keepdims=True)
    energy = ((centered**2)@WIDTHS).mean((0, 1, 2))
    cross = ((residual*centered)@WIDTHS).mean((0, 1, 2))
    improvement = np.divide(cross**2, energy, out=np.zeros_like(cross), where=energy > 0.)
    return np.stack((delta**2@WIDTHS, improvement))

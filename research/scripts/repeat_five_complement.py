"""Cross-fit the adapted network together with a conditional similarity model."""
import numpy as np

from scripts import repeat_five_transfer_gate as gate
from scripts.repeat_five_tangent import MODES


METHODS = ('complement_shared', 'complement_marker', 'complement_raw', 'complement_learned',
           'complement_linear', 'complement_pooled', 'complement_rotated', 'complement_joint')


def calibration(y, order, h):
    """Match the exact order of the three inner blocks in both saved procedures."""
    n = len(y)
    if (y.shape != (n, 128, 6) or order.shape != (4, n, 32) or h not in range(4)
            or order.dtype.kind not in 'iu'
            or not np.all(np.sort(order.transpose(1, 0, 2).reshape(n, 128)) == np.arange(128))):
        raise ValueError('Require a full partition for each person')
    selected = np.concatenate([order[j] for j in range(4) if j != h], axis=1)
    labels = y[np.arange(n)[:, None], selected]
    if not np.isfinite(labels).all() or labels.min() < 0:
        raise ValueError('Missing labels on retained cells')
    return labels


def recover(training, query, y, expected):
    weights, error = gate.fit(training, y)
    forecasts = gate.predict(query, weights)
    np.testing.assert_array_equal(forecasts[:, -1], expected)
    return forecasts, error


def combine(training, query, y, inner, outer, original):
    """Reproduce study 553 and change only the second input before each new fit."""
    _, gap = recover(training, query, y, original)
    p, q = training.copy(), query.copy()
    weights, predictions = {}, {}
    for i, mode in enumerate(MODES):
        p[:, 1] = inner[:, i]
        q[:, 1] = outer[:, i]
        weights[mode], error = gate.fit(p, y)
        gap = max(gap, error)
        estimates = gate.predict(q, weights[mode])
        predictions[mode] = estimates[:, -1]
        if mode == 'joint':
            for stage in ('shared', 'marker'):
                predictions[stage] = estimates[:, gate.METHODS.index('gating_'+stage)]
    return np.stack([predictions[k.removeprefix('complement_')] for k in METHODS], 1), weights, gap

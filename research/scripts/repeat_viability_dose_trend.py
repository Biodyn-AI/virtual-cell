"""Adjust the trend across a three-by-three dose grid using the reporting range."""
import numpy as np

from scripts.repeat_viability_ceiling import decide


def combine(mono, network, residual, local, additive, *, mode='trend', weights=None):
    """Return a raw estimate, so the same reporting rule can be applied to all methods."""
    if weights is None:
        weights = decide(mono)
    if (mono.shape != (len(mono), 2, 3) or not len(mono) or not np.isfinite(mono).all()
            or weights.shape != (len(mono),) or not np.isin(weights, [0., .5, 1.]).all()
            or mode not in ('trend', 'reverse', 'omit', 'fixed')
            or any(t.shape != (len(mono), 3, 3) or not np.isfinite(t).all()
                   for t in (network, residual, local, additive))):
        raise ValueError('Require aligned singles, base forecasts and one reporting decision per grid')
    bounded = .75*network + .25*residual
    above = .75*local + .25*additive
    weight = weights[:, None, None]
    estimate = bounded*(1.-weight) + above*weight
    if mode == 'omit':
        return estimate

    # At a possible ceiling there is no adjustment for the lower dose positions.
    dose = (np.add.outer(np.arange(3), np.arange(3))-2)/2.
    shift = (weight == 0.)*np.maximum(dose, 0.) - (weight == 1.)*dose
    size = 2. if mode == 'fixed' else np.minimum(np.ptp(mono, axis=(1, 2))/10., 3.)[:, None, None]
    return estimate + (-size if mode == 'reverse' else size)*shift

"""Estimate common and drug-specific changes in repeated single-agent measurements."""
import numpy as np

from scripts.repeat_viability_median import _coordinates, project
from scripts.repeat_viability_screen_rule import classify, project as screen


def shifts(delta):
    """Estimate random effects from cross-drug and within-drug second moments."""
    if delta.shape != (len(delta), 2, 3) or not len(delta) or not np.isfinite(delta).all():
        raise ValueError('Require a finite two-by-three difference for each grid')
    means = delta.mean(axis=2, keepdims=True)
    total = np.mean(delta**2)
    cross = np.mean(means[:, 0]*means[:, 1])
    # Each axis has three distinct unordered dose pairs.
    within = np.mean(delta * np.roll(delta, 1, axis=2))
    common = max(0., cross)
    drug = max(0., within-common)
    noise = max(0., total-common-drug)

    residual = 3*drug+noise
    common_weight = 6*common/(6*common+residual) if common else 0.
    axis_weight = 3*drug/residual if drug else 0.
    shared = common_weight*means.mean(axis=1, keepdims=True)
    return shared, axis_weight*(means-shared), (common, drug, noise)


def forecast(mono, pooled, bank):
    """Apply the change in product viability to the pooled fraction of the ensemble."""
    scope = classify(mono)
    if pooled.shape != mono.shape or not np.isfinite(pooled).all():
        raise ValueError('Require matching complete pooled triples')
    keys = ('shared_no_noise', 'local_only', 'shared_uncorrected_median',
            'shared_full_order', 'pooled_public')
    if any(k not in bank or bank[k].shape != (len(mono), 3, 3)
           or not np.isfinite(bank[k]).all() for k in keys):
        raise ValueError('Require five aligned forecast grids')

    low = project(mono, (bank['shared_no_noise']+bank['local_only'])/2.)
    high = .25*bank['shared_uncorrected_median'] + .75*bank['shared_full_order']
    anchor = screen((1.-scope)*low + scope*high, scope)
    delta = 2.*(mono-pooled)
    center = mono-delta
    common, axis, (_, drug, noise) = shifts(delta)
    axis_only = 3*drug/(3*drug+noise)*delta.mean(2, keepdims=True) if drug else 0.

    base = _coordinates(pooled, 'uncorrected')[0]
    def change(shift):
        product = _coordinates(center+shift, 'uncorrected')[0]
        return (.5+.5*scope)*(product-base)

    correction = change(common+.5*axis)
    grids = dict(anchor=anchor,
                 offset_common=anchor+.5*change(common),
                 offset_axis=anchor+.5*change(.5*axis_only),
                 offset_center=anchor+.5*change(0.),
                 offset_full=anchor+correction,
                 offset_public=bank['pooled_public']+.5*correction,
                 offset=anchor+.5*correction)
    return {k: screen(v, scope) for k, v in grids.items()}

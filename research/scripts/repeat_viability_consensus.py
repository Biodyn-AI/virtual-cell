"""Denoise single-agent measurements using exact repeats within one input screen."""
from collections import defaultdict

import numpy as np

from scripts.repeat_viability_median import project
from scripts.repeat_viability_screen_rule import classify, project as screen


def consensus(mono, line, drug, dose, plate):
    """Shrink halfway to the median across plates, keeping half the local reading."""
    n = len(mono)
    if (not n or mono.shape != (n, 2, 3) or line.shape != (n,) or drug.shape != (n, 2)
            or dose.shape != mono.shape or plate.shape != (n,) or not np.isfinite(mono).all()
            or not np.isfinite(dose).all() or (dose <= 0).any() or (np.diff(dose, axis=2) <= 0).any()
            or any(v.dtype.kind != 'U' for v in (line, drug, plate)) or (line == '').any()
            or (drug == '').any() or (drug[:, 0] == drug[:, 1]).any()
            or ((plate == '').any() and (plate != '').any())):
        raise ValueError('Require single-screen identifiers, ordered doses and complete triples')

    groups = defaultdict(lambda: defaultdict(list))
    for i, j in np.ndindex(n, 2):
        key = (line[i], drug[i, j], *dose[i, j])
        # Without a plate identifier, count the matrix once for this drug.
        groups[key][plate[i] or i].append((i, j))
    pooled = np.empty_like(mono, dtype=float)
    for measurements in groups.values():
        centers = [np.median([mono[row] for row in group], axis=0) for group in measurements.values()]
        center = np.median(centers, axis=0)
        for group in measurements.values():
            for row in group:
                pooled[row] = (mono[row] + center) / 2.
    return pooled


def combine(mono, pooled, direct, adjusted):
    """Preserve more local signal when all six singles shift together."""
    scope = classify(mono)
    if pooled.shape != mono.shape or not np.isfinite(pooled).all():
        raise ValueError('Require matching pooled and original single-agent triples')

    def starting(x, bank):
        low = project(x, (bank['boost_raw']+bank['pooled_median'])/2.)
        high = .25*bank['joint_no_indicator']+.75*bank['full_order']
        return low*(1.-scope) + high*scope

    # Sum separately by drug to preserve bitwise invariance to exchanging axes.
    delta = mono-pooled
    weight = abs(delta.sum(2).sum(1))/(30.+abs(delta).sum(2).sum(1))
    w = weight[:, None, None]
    local = starting(mono, direct)
    shared = starting(pooled, adjusted)
    forecasts = dict(local_only=local, shared_only=shared, equal_share=(local+shared)/2.,
                     contrary=w*shared+(1.-w)*local,
                     pooled_public=w*direct['public_switch']+(1.-w)*adjusted['public_switch'],
                     consensus=w*local+(1.-w)*shared)
    return {name: screen(value, scope) for name, value in forecasts.items()}

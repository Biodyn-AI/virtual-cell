"""Donor-held-out adjustment of citrate profile fractions in square-root space."""

import numpy as np

from scripts.repeat_citrate_blending import adjust
from scripts.repeat_citrate_condensation import normalized


def forecast(x, y, prior, donors, held, *, anchor=True, transform_x=True, transform_y=True):
    """Return conditional six-channel predictions and the precursor coefficient."""
    n = len(donors)
    if (x.shape != (n, 17) or y.shape != (n, 6) or prior.shape != y.shape
            or donors.shape != (n,) or held.shape != (n,) or held.dtype != np.bool_
            or not held.any() or held.all()
            or np.intersect1d(donors[held], donors[~held]).size):
        raise ValueError('Require 17 features, 6 channels and a disjoint donor split')
    if not np.isfinite(x).all() or x.min() < 0:
        raise ValueError('Require finite nonnegative features')
    precursor = prior if anchor else np.full((n, 6), 1. / 6)
    train_y = y[~held]
    for fractions in (train_y, precursor):
        if (not np.isfinite(fractions).all() or fractions.min() < 0
                or not np.allclose(fractions.sum(1), 1., atol=1e-10, rtol=0.)):
            raise ValueError('Require normalized nonnegative training and precursor profiles')

    target = np.zeros((n, 6))
    target[~held] = np.sqrt(train_y) if transform_y else train_y
    if transform_y:
        precursor = np.sqrt(precursor)
    prediction, coefficient = adjust(np.sqrt(x) if transform_x else x, target,
                                     precursor[:, None, :], donors, held)
    # adjust normalizes the positive coordinates. That factor cancels when
    # their squares are normalized to a relative spectrum.
    relative = normalized(prediction[:, 0]**2) if transform_y else prediction[:, 0]
    return relative, coefficient[0]

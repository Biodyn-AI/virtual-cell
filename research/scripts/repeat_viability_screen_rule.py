"""Estimate the reporting convention using only a screen's single-agent readings."""
import numpy as np


def classify(mono):
    """Make one decision for the entire measured input panel before prediction."""
    if mono.shape != (len(mono), 2, 3) or not len(mono) or not np.isfinite(mono).all():
        raise ValueError('Require a nonempty screen of complete single-agent triples')
    above = np.count_nonzero(mono > 100.)
    if 100*above >= mono.size:
        return 1.
    if not above and 100*np.count_nonzero(mono == 100.) >= mono.size:
        return 0.
    return .5


def _check(grids, scope):
    shape = (len(grids[0]), 3, 3)
    if (not shape[0] or scope not in (0., .5, 1.)
            or any(t.shape != shape or not np.isfinite(t).all() for t in grids)):
        raise ValueError('Require aligned grids and one reporting decision')


def project(values, scope):
    """The decision covers even grids where all individual readings fall below 100."""
    _check((values,), scope)
    return values.clip(0., 100. if scope == 0. else None)


def public(smooth_min, tabicl_raw_median, isotonic, trees_residual, scope):
    """Allow the conventional and public methods the same switch between estimates."""
    _check((smooth_min, tabicl_raw_median, isotonic, trees_residual), scope)
    low = .25*smooth_min + .75*tabicl_raw_median
    high = .5*(isotonic+trees_residual)
    return low*(1.-scope) + high*scope

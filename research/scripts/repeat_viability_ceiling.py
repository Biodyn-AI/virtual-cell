"""Apply a fixed rule for single-drug readings near the reporting ceiling."""
import numpy as np


def decide(mono, *, local=False):
    """One weight for a full grid, or a control based on each pair of matched readings."""
    if mono.shape != (len(mono), 2, 3) or not len(mono) or not np.isfinite(mono).all():
        raise ValueError('Require two finite single-drug triples')
    level = np.maximum(mono[:, 0, :, None], mono[:, 1, None, :]) if local else mono.max((1, 2))
    return np.where(level > 100., 1., np.where(level == 100., 0., .5))


def mix(clean, capped, product, bounded, smooth_min, weight):
    """Combine the two response estimates using only visible evidence about censoring."""
    shape = (len(clean), 3, 3)
    if (weight.shape not in ((len(clean),), shape) or not np.isin(weight, [0., .5, 1.]).all()
            or any(t.shape != shape or not np.isfinite(t).all()
                   for t in (clean, capped, product, bounded, smooth_min))):
        raise ValueError('Require aligned grids and one decision per grid or position')
    mean = .5*(clean+capped)
    excess = mean + .5*(product-bounded)
    unbounded = (2.*excess+product)/3.
    limited = .75*mean+.25*smooth_min
    if weight.ndim == 1:
        weight = weight[:, None, None]
    return weight*unbounded + (1.-weight)*limited

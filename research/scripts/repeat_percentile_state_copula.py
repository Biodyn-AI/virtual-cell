"""Connect expected antibody ranks to probabilities of exceeding a specimen cutoff."""
import numpy as np
from scipy.special import logit, ndtr, ndtri


def latent_variance(rank_variance):
    """Invert the variance of a conditional mean rank under a normal copula."""
    bounded = np.clip(rank_variance, 0., 1./12.)
    return np.minimum(2.*np.sin(2.*np.pi*bounded), .98)


def category_logits(p, reference, cut, *, median=False, fixed=False):
    """Map two expected ranks to binary logits with participant-specific cutoffs."""
    if (p.shape != (len(p), 2) or len(p) < 2 or not (p.min() >= 0. and p.max() <= 1.)
            or reference.shape != (128, 2) or reference.dtype.kind not in 'ui' or reference.min() < 0
            or cut.shape != (2,) or not np.isfinite(cut).all() or cut.min() < 0):
        raise ValueError('Require paired ranks, 128 reference count pairs and two finite cutoffs')
    # A half count on each side keeps thresholds finite even if every reference ties.
    cdf = .5 if median else ((reference <= cut).sum(0)+.5)/129.
    v = .5 if fixed else latent_variance(p.var(0))
    location = ndtri(p.clip(.0001, .9999))*np.sqrt(2.-v)
    standardized = (location-ndtri(cdf))/np.sqrt(1.-v)
    return logit(ndtr(standardized)).clip(-8., 8.)

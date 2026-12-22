"""Calibrate count distributions using the predicted cumulative probability at each threshold."""
import numpy as np

from scripts.repeat_surface_fusion import project
from scripts.repeat_surface_score import GRID, WIDTHS

METHODS = ('shape_linear','shape_no_level','shape_no_interactions','shape_common',
           'shape_marker','shape_strong','shape_rotated','shape401')


def design(cdf, anchor):
    cdf = np.asarray(cdf,dtype=float)
    if cdf.ndim!=3 or cdf.shape[0]!=50 or cdf.shape[2]!=len(WIDTHS) or not 0<=anchor<50:
        raise ValueError('Require 50 ordered forecasts and one valid anchor index')
    base = cdf[anchor]
    t = 2*base-1
    u = base*(1-base)
    level = 2*np.log1p(GRID[:-1])/np.log1p(GRID[-1])-1
    delta = np.delete(cdf,anchor,axis=0)-base
    return np.concatenate([delta,delta*t,np.stack([u,u*t,u*level,u*t*level])])


def moments(cdf, counts, anchor):
    """The last coordinate is the residual of the initial cumulative forecast."""
    x = design(cdf,anchor)
    residual = (counts[:,None]<=GRID[:-1])-cdf[anchor].astype(float)
    rows = np.concatenate([x,residual[None]])
    rows *= np.sqrt(WIDTHS/len(counts))
    flat = rows.reshape(len(rows),-1)
    return flat@flat.T


def fit(systems, exclude=None):
    if exclude is not None and exclude not in systems:
        raise ValueError('Unknown cohort')
    mean = np.mean([v for k,v in systems.items() if k!=exclude],axis=0)
    if mean.shape!=(7,103,103) or not np.isfinite(mean).all():
        raise ValueError('Require complete moments for all seven markers')
    pooled = mean.mean(0)
    out = np.zeros((7,len(METHODS),102))
    for j,marker in enumerate(mean):
        for i,method in enumerate(METHODS):
            g = .75*marker+.25*pooled
            if method=='shape_common':
                g = pooled
            if method=='shape_marker':
                g = marker
            scale = .025*np.maximum(1.e-6,g.diagonal()[:49]).mean()
            if method=='shape_strong':
                scale *= 10
            penalty = np.full(102,scale)
            penalty[49:] *= 4
            keep = np.ones(102,dtype=bool)
            if method in ('shape_linear','shape_no_interactions'):
                keep[49:98] = False
            if method in ('shape_linear','shape_no_level'):
                keep[98:] = False
            system = g[:-1,:-1]+np.diag(penalty)
            out[j,i,keep] = np.linalg.solve(system[np.ix_(keep,keep)],g[:-1,-1][keep])
    return out


def predict(cdf, anchor, weights):
    """Rotate only the interaction multiplier in the negative control."""
    if weights.shape!=(len(METHODS),102) or not np.array_equal(weights[-2],weights[-1]):
        raise ValueError('Expected the same fitted coefficients for the rotation and nominee')
    x = design(cdf,anchor)
    base = cdf[anchor].astype(float)
    flat = x.reshape(len(x),-1)
    raw = base+(weights@flat).reshape(len(weights),*base.shape)
    # Retain contributions on the original scale before imposing shape constraints.
    slopes = (weights[-1,49:98]@flat[:49]).reshape(base.shape)
    t = 2*base-1
    raw[-2] += slopes*(np.roll(t,1,axis=0)-t)
    parts = np.stack([(weights[-1,:49]@flat[:49]).reshape(base.shape),slopes*t,
                      (weights[-1,98:]@flat[98:]).reshape(base.shape)])
    return project(raw),raw,parts

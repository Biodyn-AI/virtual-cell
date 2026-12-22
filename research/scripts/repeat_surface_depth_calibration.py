"""Calibrate disagreements that appear across several antibody predictions in the same cell."""
import numpy as np

from scripts.repeat_surface_fusion import design, fit_residual, project
from scripts.repeat_surface_fusion_lean import COMPACT, REQUIRED
from scripts.repeat_surface_score import WIDTHS


def load_difference(delta):
    """Mean difference in negative expected log count on the other six markers."""
    integrated = delta @ WIDTHS
    return ((integrated.sum(axis=1, keepdims=True)-integrated)/(integrated.shape[1]-1))[..., None]


def columns(cdf, query):
    """Distinguish common measurement shifts from changes specific to a single antigen."""
    base, original = design({key: cdf[key] for key in REQUIRED}, query)
    terms = {key: original[key] for key in COMPACT}
    uncertain = base*(1-base)
    width = np.maximum(uncertain @ WIDTHS, .10)[..., None]
    # The derivative of a logistic CDF scales inversely with its integrated variance.
    # This term only approximates a location shift. The projection preserves the CDF.
    slope = uncertain / width
    terms['shared'] = slope*load_difference(terms['kumo'])
    terms['shared_linear'] = slope*load_difference(terms['delta_ridge_normal_100'])
    if 'adapted' in cdf:
        delta = cdf['adapted'] - base
        terms.update(adapted=delta, adapted_bias=np.broadcast_to(delta.mean(0), delta.shape),
                     adapted_shared=slope*load_difference(delta),
                     adapted_shape=delta*(2*base-1), adapted_width=delta*width)
    return base, terms


def fit(keys, gram):
    ablated = [k for k in keys if not k.startswith('adapted')]
    return fit_residual(keys, gram, .0003), fit_residual(keys, gram, .0003, ablated)


def calibrated(cdf, query, weights):
    estimate, terms = columns(cdf, query)
    # Allocate separately because terms can share storage with the original base.
    estimate = estimate.copy()
    for key, coefficient in weights.items():
        estimate += coefficient*terms[key]
    return project(estimate).astype('float32')

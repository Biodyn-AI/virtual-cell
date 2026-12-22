"""Calibrate probability shape and local errors after blending the new and historical networks."""
import numpy as np
from scipy.spatial.distance import cdist

from scripts.repeat_surface_fusion import fit_residual, moments, project
from scripts.repeat_surface_score import GRID, WIDTHS

SOURCES = ('channel', 'combined', 'kumo', 'sparse', 'observed', 'tabdpt', 'forest_shared_8',
           'continued_refit', 'pooled', 'channel_conditional')
ARMS = ('shape', 'experts', 'local', 'probability')


def design(x, y, query, field, ref):
    """Use only the participant's visible packet, forecasts and out-of-fold predictions."""
    shape = (len(query), 6, 64)
    if (x.shape != (128, 7) or y.shape != (128, 6) or query.shape != (len(query), 7)
            or not len(query) or set(field) != set(SOURCES) or ref.shape != (2, 128, 6, 64)
            or any(t.dtype.kind not in 'ui' or t.min() < 0 for t in (x, y, query))
            or any(p.shape != shape for p in field.values())
            or any(not (p.min() >= 0 and p.max() <= 1 and np.diff(p).min() >= -1e-5)
                   for p in [ref, *field.values()])):
        raise ValueError('Require exactly the historical inputs and aligned forecasts')
    base = field['channel'].astype(float)
    variance = base * (1 - base)
    mean = base.mean(0)
    between = base - mean
    slope = 2 * base - 1
    logged = np.log1p(x.astype(float))
    visible = np.log1p(query.astype(float))
    depth = np.median(visible - np.median(logged, axis=0), axis=1)
    depth = ((depth - depth.mean()) / max(depth.std(), .15)).clip(-3, 3)[:, None, None]
    terms = dict(location=variance, sharpness=slope * variance, centered=between,
                 depth=variance * depth, depth_shape=slope * variance * depth,
                 taper=variance * between)
    # Differences between a neural forecast and a local fit can have different
    # directions in the center and tails of the distribution.
    move = field['kumo'] - base
    strength = np.sqrt((move**2) @ WIDTHS)[..., None]
    width = (variance @ WIDTHS)[..., None]
    terms.update(expert_asymmetry=move * slope, expert_center=move * variance,
                 expert_strength=move * strength, expert_width=move * width,
                 expert_depth=move * depth, expert_taper=between * strength)
    for k in SOURCES[1:-1]:
        terms['expert_' + k] = field[k] - base

    # Estimate errors on the 128 paired cells with each 32-row block held out.
    # No hidden query outcomes enter either kernel or any feature.
    prior, local = ref.astype(float)
    calibrated = .8 * prior + .2 * local
    errors = (y[..., None] <= GRID[:-1]) - calibrated
    center = errors.mean(0)
    terms['local_gate'] = field['channel_conditional'] - base
    terms['local_bias'] = np.broadcast_to(center, shape)
    scale = logged.std(0).clip(.3)
    known = np.exp(-cdist(visible / scale, logged / scale, 'sqeuclidean') / 10)

    def coordinates(values):
        return (values * np.sqrt(WIDTHS)).reshape(len(values), -1)

    profile = np.exp(-cdist(coordinates(base), coordinates(calibrated), 'sqeuclidean') / .5)
    centered = (errors - center).reshape(128, -1)
    for key, kernel in [('visible', known), ('profile', profile), ('both', profile * known)]:
        correction = (kernel @ centered / (1 + kernel.sum(1, keepdims=True))).reshape(shape)
        terms['local_' + key] = correction
        terms['local_center_' + key] = 4 * variance * correction
        terms['local_location_' + key] = variance * (correction @ WIDTHS)[..., None] / width.clip(.1)
    return base, terms


def fit(names, records, omit=None):
    if (len(records) != 4 or (omit is not None and omit not in records)
            or any(len(group) == 0 for group in records.values())):
        raise ValueError('Require all four studies and a known omission')
    gram = np.mean([np.mean(group, axis=0) for key, group in records.items() if key != omit], axis=0)
    common = [k for k in names if not k.startswith(('expert_', 'local_'))]
    subsets = {'shape': common, 'experts': [k for k in names if not k.startswith('local_')],
               'local': [k for k in names if not k.startswith('expert_')], 'probability': names}
    return {arm: fit_residual(names, gram, .0003, subset) for arm, subset in subsets.items()}


def apply(base, terms, coefficients):
    proposed = base.copy()
    for k, coefficient in coefficients.items():
        proposed += terms[k] * coefficient
    return project(proposed).astype(np.float32)

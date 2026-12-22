"""Calibrate conditional distributions from held predictions on paired cells."""
import numpy as np
from scipy.spatial.distance import cdist

from scripts import repeat_panel_probability as probability
from scripts.repeat_panel_probability import SOURCES, apply, moments
from scripts.repeat_surface_fusion import fit_residual
from scripts.repeat_surface_score import GRID, WIDTHS

ARMS = ('local', 'smoothed', 'agreement', 'kernel')


def smooth(gram, residual):
    """Kernel ridge for centered reference errors, with the query mean removed."""
    training = gram[:128, :128] + 8 * np.eye(128)
    centered = residual - residual.mean(0)
    weights = np.linalg.solve(training, centered.reshape(128, -1))
    adjustment = (gram[128:, :128] @ weights).reshape(-1, 6, 64)
    return adjustment - adjustment.mean(0)


def design(x, y, query, field, ref):
    base, prior = probability.design(x, y, query, field, ref)
    terms = {k: v for k, v in prior.items() if not k.startswith('expert_')}
    neural, local = ref.astype(float)
    expected = .8 * neural + .2 * local
    residual = (y[..., None] <= GRID[:-1]) - expected
    # Keep both the reference Gram matrix and query-to-reference block. Neither
    # the number nor order of query cells changes the fitted ridge weights.
    visible = np.log1p(np.vstack((x, query)).astype(float))
    visible /= visible[:128].std(0).clip(.3)
    known = np.exp(-cdist(visible, visible[:128], 'sqeuclidean') / 10)
    profile = (np.concatenate((expected, base)) * np.sqrt(WIDTHS)).reshape(len(visible), -1)
    similar = np.exp(-cdist(profile, profile[:128], 'sqeuclidean') / .5)
    variance = 4 * base * (1 - base)
    for name, gram in [('visible', known), ('profile', similar), ('both', known * similar)]:
        correction = smooth(gram, residual)
        terms['kernel_' + name] = correction
        terms['kernel_center_' + name] = variance * correction

    # A target's local fit can be reliable even when the average target is not.
    # Measure how often it corrects the network, relative to their disagreement.
    gap = local - neural
    inner = (gap * residual) @ WIDTHS
    disagreement = (gap**2) @ WIDTHS
    strength = (inner.mean(0) / (.02 + disagreement.mean(0))).clip(-.5, .8)
    motion = field['kumo'] - field['combined'].astype(float)
    terms['agreement_marker'] = motion * strength[None, :, None]
    terms['agreement_shared'] = motion * strength.mean()
    # Split the difference with the historical combination where neither local
    # expert moved consistently in the right direction.
    terms['agreement_prior'] = field['pooled'] - base
    terms['agreement_prior_weak'] = terms['agreement_prior'] * (1 - np.abs(strength))[None, :, None]
    return base, terms


def fit(names, records, omit=None):
    if len(records) != 4 or (omit is not None and omit not in records) or not all(map(len, records.values())):
        raise ValueError('Require four nonempty studies and a known omission')
    gram = np.mean([np.mean(group, axis=0) for key, group in records.items() if key != omit], axis=0)
    subsets = {'local': [k for k in names if not k.startswith(('kernel_', 'agreement_'))],
               'smoothed': [k for k in names if not k.startswith('agreement_')],
               'agreement': [k for k in names if not k.startswith('kernel_')], 'kernel': names}
    return {arm: fit_residual(names, gram, .0003, subset) for arm, subset in subsets.items()}

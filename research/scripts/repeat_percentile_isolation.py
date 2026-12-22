"""Remove second-stage inputs fitted on outcomes of other assessment cohorts."""
import numpy as np

from scripts.repeat_percentile_interactions import SELECTED, design


def project_indices(group='selected'):
    """Study 250 order. Columns 53 through 57 are the five study 242 calibrations."""
    if group not in ('selected', 'all'):
        raise ValueError('Unknown component group')
    original = SELECTED if group == 'selected' else np.arange(84)
    return original[(original < 53) | (original >= 58)]


def components(base, public):
    """Fixed and reference-only forecasts, before fitting the study weights."""
    if (base.ndim != 3 or base.shape[0] != 84 or base.shape[1] < 2 or base.shape[2] != 6
            or public.shape != (6, *base.shape[1:])):
        raise ValueError('Require 84 historical and six public estimates for the same cells')
    clean = np.concatenate((base[project_indices()], public))
    if not (clean.min() >= 0 and clean.max() <= 1):
        raise ValueError('Invalid retained forecast')
    return clean


def interaction_design(base):
    """Mask before expansion and remove the five columns in each interaction block."""
    masked = base.copy()
    masked[53:58] = 0.
    keep = np.isin(SELECTED, project_indices())
    return design(masked)[:, np.tile(keep, 5)]

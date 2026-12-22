"""Prevent any study or repeated New York visit from crossing a calibration split."""
import re

import numpy as np


def groups(names):
    studies = []
    for key in names:
        if re.fullmatch(r'P[1-6]_[0-9]+', key):
            studies.append('NewYork')
        elif '-' in key and key.split('-')[0]:
            studies.append(key.split('-')[0])
        else:
            raise ValueError('Unrecognized historical specimen key')
    study = np.asarray(studies)
    _, index = np.unique(study, return_inverse=True)
    return study, index % 3


def training_mass(mass, split, fold):
    if (mass.ndim != 1 or mass.shape != split.shape or fold not in (0, 1, 2)
            or not np.isfinite(mass).all() or mass.min() < 0 or not np.any(split == fold)):
        raise ValueError('Expected complete historical weights and a populated fold')
    selected = np.where(split == fold, 0., mass)
    if not selected.sum():
        raise ValueError('No training specimens remain')
    return selected / selected.sum()

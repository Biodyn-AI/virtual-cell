"""Measure whether correctly pairing intervention identities improves RNA profile correlation."""

import numpy as np


def paired_excess(truth, predicted):
    """Compare each matched correlation with the average over every incorrect candidate."""

    def unit_norm(matrix):
        centered = matrix - matrix.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        return np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 1.0e-12)

    if truth.shape != predicted.shape or len(truth) < 2:
        raise ValueError('Specificity requires paired profiles of at least two interventions')
    y, p = unit_norm(truth.astype(float)), unit_norm(predicted.astype(float))
    matched = (y * p).sum(axis=1)
    all_candidates = y @ p.sum(axis=0)
    return matched - (all_candidates - matched) / (len(y) - 1)

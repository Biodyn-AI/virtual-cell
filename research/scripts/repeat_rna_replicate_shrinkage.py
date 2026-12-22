"""Estimate measurement shrinkage by predicting one baseline culture from its peers."""

import numpy as np


def choose_strength(converted, covered, strengths=(0, 20, 100, 200, 1000, 5000)):
    converted = np.asarray(converted, float)
    covered = np.asarray(covered, float)
    if (converted.shape != covered.shape or covered.ndim != 2 or covered.shape[1] < 2
            or not np.isfinite(covered).all() or not np.isfinite(converted).all()
            or np.any(covered < converted) or np.any(converted < 0) or not strengths or min(strengths) < 0):
        raise ValueError("Invalid baseline replicate counts or shrinkage grid")
    errors = {strength: [] for strength in strengths}
    for r in range(covered.shape[1]):
        others = np.arange(covered.shape[1]) != r
        total_c, total_t = converted[:, others].sum(1), covered[:, others].sum(1)
        measurable = (total_t > 0) & (covered[:, r] > 0)
        if not measurable.any() or total_c.sum() == 0:
            raise ValueError("No comparable baseline signal in a culture")
        typical = total_c.sum() / total_t.sum()
        # Correct library-wide conversion efficiency with the calibration genes.
        # The withheld culture's gene-specific fraction occurs only in the loss.
        held_typical = converted[:, r].sum() / covered[:, r].sum()
        observed = converted[measurable, r] / covered[measurable, r]
        for strength in strengths:
            pooled = (total_c[measurable] + strength * typical) / (total_t[measurable] + strength)
            prediction = np.clip(pooled * held_typical / typical, 0, 1)
            errors[strength].append(float(np.abs(prediction - observed).mean()))
    scores = {strength: float(np.mean(loss)) for strength, loss in errors.items()}
    return min(scores, key=lambda strength: (scores[strength], strength)), scores

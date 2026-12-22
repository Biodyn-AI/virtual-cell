"""Estimate per-base RNA label retention after washout in a calibrated human cell assay."""

import hashlib
import numpy as np


def training_gene(gene):
    key = hashlib.sha256(("human-rna-6h-v1/" + gene).encode()).digest()
    return int.from_bytes(key[:8], "big") % 3 == 0


def project_counts(labeled, covered, typical, strength=200.0):
    """Shrink a noisy baseline proportion toward the measured calibration population."""
    labeled, covered = np.asarray(labeled, float), np.asarray(covered, float)
    if (labeled.shape != covered.shape or not np.isfinite(labeled).all()
            or not np.isfinite(covered).all() or np.any(labeled < 0)
            or np.any(labeled > covered) or not 0 <= typical <= 1
            or not np.isfinite(strength) or strength <= 0):
        raise ValueError("Invalid converted or covered base counts")
    return (labeled + strength * typical) / (covered + strength)


def predict_decay(initial, centered_rate, hours, scale, power, background):
    """Predict an assay's conversion fraction as the retained signal approaches background."""
    initial, centered_rate = np.asarray(initial, float), np.asarray(centered_rate, float)
    if (initial.shape != centered_rate.shape or not np.isfinite(initial).all()
            or not np.isfinite(centered_rate).all() or np.any((initial < 0) | (initial > 1))
            or not np.isfinite([hours, scale, power, background]).all()
            or min(hours, scale, power) < 0 or not 0 <= background <= 1):
        raise ValueError("Invalid physical rates, times or fractions")
    remaining = np.exp(-hours * scale * np.exp(np.clip(power * centered_rate, -12, 12)))
    return initial * remaining + background * (1 - remaining)


def fit_decay(initial, centered_rate, observed, hours, *,
              scales=(0.015, 0.03, 0.06, 0.09, 0.12, 0.18, 0.25, 0.4, 0.7),
              powers=(0., .25, .5, .75, 1., 1.5)):
    """Minimize calibration MAE over rate scales, with an exact fitted background at each rate."""
    initial = np.asarray(initial, float)
    observed = np.asarray(observed, float)
    if (initial.ndim != 1 or not len(initial) or observed.shape != initial.shape
            or not np.isfinite(initial).all() or np.any((initial < 0) | (initial > 1))
            or not np.isfinite(observed).all() or np.any((observed < 0) | (observed > 1))
            or hours <= 0 or not len(scales) or not len(powers)
            or not np.isfinite(scales).all() or not np.isfinite(powers).all()
            or min(scales) <= 0 or min(powers) < 0):
        raise ValueError("Expected finite calibration fractions and positive rate scales")
    best = None
    for scale in scales:
        for power in powers:
            remaining = predict_decay(np.ones(len(initial)), centered_rate, hours, scale, power, 0.)
            weight = 1 - remaining
            # For this retention curve, absolute error is a weighted absolute
            # deviation about the implied per-gene background. Its minimizer is
            # the weighted median, projected onto the allowed fractional range.
            residual = np.divide(observed - initial * remaining, weight,
                                 out=np.zeros_like(initial), where=weight > 0)
            order = np.argsort(residual, kind="stable")
            midpoint = np.searchsorted(np.cumsum(weight[order]), weight.sum() / 2)
            background = float(np.clip(residual[order[midpoint]], 0., 1.))
            predicted = initial * remaining + background * weight
            candidate = (float(np.mean(abs(predicted - observed))), scale, power, background)
            if best is None or candidate < best:
                best = candidate
    return best[1:]

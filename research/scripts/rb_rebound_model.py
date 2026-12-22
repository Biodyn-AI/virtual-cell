"""Fractional recovery and selective expansion at a later phospho-RB measurement."""
import numpy as np


def expand(fraction, multiplier):
    fraction = np.asarray(fraction, float)
    if not np.isfinite(fraction).all() or np.any((fraction < 0) | (fraction > 1)) or not multiplier > 0:
        raise ValueError("Expected a fraction in [0, 1] and positive expansion")
    return fraction * multiplier / (1. + (multiplier - 1.) * fraction)


def transfer(early, control, recovery):
    # Recruitment can close a deficit and cannot reduce already high populations.
    early = np.asarray(early, float)
    return np.clip(early + recovery * np.maximum(0., control - early), 0., 1.)


def activation(early, late, control):
    early, late = np.asarray(early), np.asarray(late)
    room = np.maximum(control - early, 0.)
    return float(np.clip(room @ (late - early) / (room @ room), 0., 1.)) if np.any(room) else 0.


def calibrated_changes(early, late, control, anchor):
    early, late = np.asarray(early), np.asarray(late)
    return {"add": float(late[anchor] - early[anchor]),
            "recruit": activation(early[[anchor]], late[[anchor]], control)}


def native_observer(early_signal, late_signal, early_fraction, control):
    # Use the same anchored least-squares observation map for the SBML and Hill outputs.
    early_deficit = 1. - np.asarray(early_signal)
    scale = (early_deficit @ (control - np.asarray(early_fraction))) / (early_deficit @ early_deficit)
    return np.clip(control - max(0., scale) * (1. - np.asarray(late_signal)), 0., 1.)

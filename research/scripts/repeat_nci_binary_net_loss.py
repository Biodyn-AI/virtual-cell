"""Physical risk features and exact Brier ranges for a complete NCI dose curve."""

import numpy as np


def physical_risk_features(curves, names, mode="full", scale_fraction=1.):
    curves = np.asarray(curves, dtype=float)
    if (curves.ndim != 3 or curves.shape[1:] != (3, len(names))
            or mode not in ("full", "fixed_scale", "own") or not np.isfinite(curves).all()):
        raise ValueError("Expected finite three-dose features in ascending concentration order")
    names = list(names)

    def field(name):
        return curves[:, :, names.index(name)]

    previous = field("previous_growth")
    center = (previous + field("unshrunk_rate")) / 2 if mode == "own" else field("shrunk_blend")
    minimum_dose = np.argmin(center, axis=1)
    rows = np.arange(len(center))
    if mode == "full":
        within = field("within_cell_growth")[rows, minimum_dose]
        between = field("between_cell_growth")[rows, minimum_dose]
        peer_fraction = 1 - field("own_weight_growth")[rows, minimum_dose]
        scale = np.clip(np.hypot(within, between * peer_fraction), 3, 100)
        if not 0 <= scale_fraction <= 1:
            raise ValueError("Historical scale fraction must lie between zero and one")
        if scale_fraction != 1:
            scale = np.exp((1 - scale_fraction) * np.log(15.) + scale_fraction * np.log(scale))
    else:
        scale = np.full(len(center), 15.)
    ordered = np.sort(center, axis=1)
    days = field("days_since_previous")
    if np.any(days <= 0) or not np.all(days == days[:, :1]):
        raise ValueError("Each curve needs one strictly positive calibration interval")
    signed = np.column_stack([-ordered[:, 0], -previous.min(axis=1),
                              -field("constant_viability").min(axis=1), ordered[:, 1] - ordered[:, 0]])
    return np.column_stack([np.clip(signed / scale[:, None], -25, 25), np.log(scale), np.log1p(days[:, 0])])


def brier_endpoints(nominee, rival):
    p, q = np.broadcast_arrays(np.asarray(nominee, dtype=float), np.asarray(rival, dtype=float))
    if not (np.all((0 <= p) & (p <= 1)) and np.all((0 <= q) & (q <= 1))):
        raise ValueError("Brier loss requires probabilities in the unit interval")
    absent = q**2 - p**2
    present = (1 - q)**2 - (1 - p)**2
    return np.minimum(absent, present), np.maximum(absent, present)

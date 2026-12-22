"""Allocate donor-disjoint dose intervals and bound paired probabilistic forecast loss."""

import hashlib

import numpy as np

from repeat_drug_predictive_width import LEVELS


def hash_key(value):
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big")


def centered_doses(doses):
    ordered = np.unique(doses)
    if not np.isfinite(ordered).all() or np.any(ordered <= 0):
        raise ValueError("Expected finite positive concentrations")
    if len(ordered) < 5:
        return None
    # Lower of the two central ranks when an even number of doses is available.
    middle = (len(ordered) - 1) // 2
    return tuple(map(float, ordered[middle - 2:middle + 3]))


def donor_role(family, site, available_sites):
    if site not in available_sites:
        raise ValueError("Donor is missing from this site")
    bucket = hash_key("dose-interval-v1/split/" + family) % 5
    if bucket < 2:
        return "fit"
    if bucket == 2:
        return "calibration"
    if len(available_sites) == 1:
        return "receiving"
    if available_sites != {"CTRPv2", "GDSC2"}:
        raise ValueError("Unknown receiving laboratory")
    chosen = ("CTRPv2", "GDSC2")[hash_key("dose-interval-v1/site/" + family) % 2]
    return "receiving" if chosen == site else "omit"


def score_difference_bounds(first, second):
    """Exact range of WIS(first,y) minus WIS(second,y) over every real value of y."""
    first, second = np.asarray(first, float), np.asarray(second, float)
    if (first.ndim != 2 or first.shape[1] != len(LEVELS) or first.shape != second.shape
            or not np.isfinite(first).all() or not np.isfinite(second).all()
            or np.any(np.diff(first, axis=1) < 0) or np.any(np.diff(second, axis=1) < 0)):
        raise ValueError("Expected two arrays of ordered forecast quantiles")
    # Paired loss is piecewise linear between these points and constant on both tails.
    knots = np.column_stack([first, second])
    def at_knots(quantiles):
        delta = knots[:, :, None] - quantiles[:, None, :]
        return 2 * np.maximum(LEVELS * delta, (LEVELS - 1) * delta).mean(axis=2)
    gap = at_knots(first) - at_knots(second)
    return gap.min(axis=1), gap.max(axis=1)

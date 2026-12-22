"""Analytic promoter-rate contracts; this module does not change source models."""

import math


def concentration_rhs(active, inactive, activation, inactivation, volume,
                      multiply_extent_by_volume):
    """Translate a reaction extent into a concentration derivative at fixed volume."""
    if volume <= 0:
        raise ValueError("Compartment volume must be positive")
    extent = activation * inactive - inactivation * active
    if multiply_extent_by_volume:
        extent *= volume
    return extent / volume


def conserved_promoter_solution(active, inactive, activation, inactivation, seconds):
    """Exact per-second two-state mean dynamics for a conserved promoter pool."""
    if activation + inactivation <= 0 or seconds < 0:
        raise ValueError("Require positive total switching rate and nonnegative time")
    total = active + inactive
    equilibrium = total * activation / (activation + inactivation)
    active_now = equilibrium + (active - equilibrium) * math.exp(-(activation + inactivation) * seconds)
    return active_now, total - active_now

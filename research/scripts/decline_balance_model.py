"""Account for viable expansion and measured dead material in historical mammary cultures."""

import math

import numpy as np


def death_rate(initial_live, live, initial_dead, dead, hours):
    if min(initial_live, live, hours) <= 0 or min(initial_dead, dead) < 0:
        raise ValueError("Death-rate reconstruction needs positive exposure and nonnegative dead counts")
    # A constant net rate yields an analytical integral of the viable population.
    log_fold = math.log(live / initial_live)
    exposure = hours * initial_live if abs(log_fold) < 1e-10 else hours * (live - initial_live) / log_fold
    return max(0.0, dead - initial_dead) / exposure


def matched_treated(fraction, vehicle_fraction, vehicle_fold):
    if not 0 <= fraction <= 1 or not 0 < vehicle_fraction <= 1 or vehicle_fold < 1:
        raise ValueError("Expected eligible fractions and an expanding vehicle culture")
    return 1 + fraction * (vehicle_fold - 1) / vehicle_fraction


def interpolate_dose(points, dose):
    if dose <= 0 or not points:
        raise ValueError("Expected a positive dose and measured reference concentrations")
    points = sorted(points)
    doses, values = zip(*points)
    close = np.flatnonzero(np.abs(np.log(np.asarray(doses) / dose)) <= np.log(1.01))
    if len(close) > 1:
        raise ValueError("Ambiguous reference dose")
    if len(close):
        return float(values[close[0]])
    if not doses[0] < dose < doses[-1]:
        return None
    return float(np.interp(np.log(dose), np.log(doses), values))


def prefix_rate(hours, counts):
    use = hours <= 24
    t = hours[use]
    x = counts[use]
    if len(t) < 2 or t[0] > t[-1] - 12 or min(x) <= 0:
        raise ValueError("Missing positive twelve-hour receiving prefix")
    # Geometric interpolation preserves a constant exponential rate.
    return (np.log(x[-1]) - np.interp(t[-1] - 12, t, np.log(x))) / 12

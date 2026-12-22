"""Forecast native NCI growth using previous acquisitions and current vehicle growth."""

import numpy as np


def growth_percent(log_treated_fold, log_vehicle_fold):
    """Convert log fold growth since time zero to NCI percentage growth."""
    treated = np.asarray(log_treated_fold, dtype=float)
    vehicle = np.asarray(log_vehicle_fold, dtype=float)
    if not np.isfinite(treated).all() or not np.isfinite(vehicle).all() or (vehicle <= 0).any():
        raise ValueError("Growth transfer requires finite, growing vehicle controls")
    return 100 * np.expm1(treated) / np.where(treated > 0, np.expm1(vehicle), 1.)


def historical_projections(growth_history, treated_history, control_history, current_control):
    """Each chronological input row summarizes one earlier independent acquisition date."""
    growth, treated, control = [np.asarray(v, dtype=float) for v in
                                (growth_history, treated_history, control_history)]
    if (growth.ndim != 1 or len(growth) < 3 or treated.shape != growth.shape
            or control.shape != growth.shape or not np.isfinite([growth, treated, control]).all()
            or np.any(control <= 0)):
        raise ValueError("Expected at least three aligned dated acquisitions with growing controls")
    rate = np.median(treated / control)
    # Estimate how the treated population tracks day-to-day control growth.
    # A finite prior on the slope pulls short, noisy histories toward a
    # constant ratio of treated and untreated log growth rates.
    control_center = np.median(control)
    treated_center = np.median(treated)
    dx = control - control_center
    dz = treated - treated_center
    prior_strength = .25
    slope = (np.dot(dx, dz) + prior_strength * rate) / (np.dot(dx, dx) + prior_strength)
    corrected = current_control * slope + np.median(treated - slope * control)
    last_fractions = treated - control
    projected = {
        "division_normalized": rate * current_control,
        "regularized_rate": corrected,
        "constant_viability": np.median(last_fractions) + current_control,
        "constant_treated_growth": treated_center,
    }
    names = list(projected)
    forecasts = dict(zip(names, growth_percent(list(projected.values()), current_control)))
    forecasts.update(history_median=np.median(growth), history_mean=np.mean(growth),
                     latest=growth[-1], last_three_median=np.median(growth[-3:]),
                     matched_vehicle=growth[np.argmin(abs(control-current_control))])
    return forecasts

"""Profile the two-interval RNA washout fit over its original physical bounds."""
import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from repeat_rna_three_clock import assay_fit, check_inputs
from repeat_rna_washout_history import retention


def clearance_profile(counts, rate, step, scale_points=31, clearance_points=41):
    """Return each fixed-clearance optimum and the best verified two-parameter fit."""
    check_inputs(counts, rate, step)
    if min(scale_points, clearance_points) < 3:
        raise ValueError("Both log grids need at least three points")
    fractions = (counts[..., 0]+.5)/(counts[..., 1]+1.)
    changes = np.diff(np.log(fractions), axis=1)

    def residual(scale, clearance):
        # A leading grid axis evaluates several trial rate multipliers at once.
        trial_rates = np.asarray(scale)[..., None]*rate
        first = np.log(retention(step, trial_rates, clearance))
        end = np.log(retention(2*step, trial_rates, clearance))
        return np.stack([np.median(changes[:, 0]-first, axis=-1),
                         np.median(changes[:, 1]-(end-first), axis=-1)], axis=-1)

    log_scales = np.linspace(np.log(.125), np.log(8.), scale_points)
    low = np.log([.125, .02/step])
    high = np.log([8., 128./step])
    profile = []
    for clearance in np.geomspace(.02/step, 128./step, clearance_points):
        grid = residual(np.exp(log_scales), clearance)
        i = int(np.argmin(np.sum(grid**2, axis=1)))
        def loss(log_scale):
            return float(np.sum(residual(np.exp(log_scale), clearance)**2))
        fitted = minimize_scalar(loss, method='bounded', bounds=(
            log_scales[max(0, i-1)], log_scales[min(scale_points-1, i+1)]))
        log_scale = min((log_scales[i], fitted.x), key=loss)
        profile.append(dict(scale=float(np.exp(log_scale)), clearance=float(clearance),
                            residual_rms=float(np.sqrt(loss(log_scale)/2))))

    original_scale, original_clearance, _, _ = assay_fit(counts, rate, step)
    best = min(profile, key=lambda row: row['residual_rms'])
    points = [[original_scale, original_clearance], [best['scale'], best['clearance']]]
    def log_residual(log_parameters):
        return residual(*np.exp(log_parameters))
    for initial in points.copy():
        fitted = least_squares(log_residual, np.log(initial), bounds=(low, high),
                               ftol=1e-12, xtol=1e-12, gtol=1e-12)
        points.append(np.exp(fitted.x))
    scale, clearance = min(points, key=lambda p: np.linalg.norm(residual(*p)))
    error = residual(scale, clearance)
    rms = float(np.sqrt(np.mean(error**2)))
    accepted = [row['clearance'] for row in profile if row['residual_rms'] <= rms+.005]
    return dict(scale=float(scale), clearance=float(clearance), residual=error.tolist(),
                residual_rms=rms, original_rms=float(np.sqrt(np.mean(
                    residual(original_scale, original_clearance)**2))),
                half_time_hours=float(np.log(2)/clearance),
                grid_half_time_range=sorted([float(np.log(2)/c) for c in
                    (min(accepted), max(accepted))]) if accepted else None,
                profile=profile)

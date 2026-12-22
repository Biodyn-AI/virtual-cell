"""Reconstruct a conditional protein dose/time response from two measured assay slices."""
from math import isclose, isfinite, log2


def predict_from_axes(dose_curve, time_course, anchor_dose, anchor_minute):
    """Return response in the original assay units for each dose and time.

    The dose curve must be measured at anchor_minute and the time course at
    anchor_dose. Supply time-matched vehicle-subtracted signals on one common
    linear scale. Their intersection sets the normalization. The predictor
    assumes dose changes the response amplitude and leaves its time shape fixed.
    """
    if anchor_dose not in dose_curve or anchor_minute not in time_course:
        raise ValueError("The measured curves must include their intersection")
    if not all(isfinite(v) for values in (dose_curve, time_course) for v in values.values()):
        raise ValueError("Both measured curves must be finite")
    reference = dose_curve[anchor_dose]
    if reference <= 0 or not isclose(reference, time_course[anchor_minute], rel_tol=1e-12):
        raise ValueError("The curves must share a positive reference measurement")
    return {dose: {minute: effect*(value/reference) for minute, value in time_course.items()}
            for dose, effect in dose_curve.items()}


def smooth_log_dose(donor_means, dose_grid, dose):
    """Shrink a response toward immediate neighbors on an equally log-spaced dose grid."""
    if (any(not isfinite(x) or x <= 0 for x in dose_grid)
            or any(a >= b for a, b in zip(dose_grid, dose_grid[1:]))
            or any(not isfinite(v) for v in donor_means.values())):
        raise ValueError("Use an ordered, positive dose grid with finite donor measurements")
    if dose not in donor_means or dose not in dose_grid:
        raise ValueError("Expected a donor measurement at the specified dose")
    position = dose_grid.index(dose)
    neighbors = [donor_means[dose_grid[i]] for i in (position-1, position+1)
                 if 0 <= i < len(dose_grid) and dose_grid[i] in donor_means]
    return (2*donor_means[dose] + sum(neighbors))/(2+len(neighbors))

def capped_dose_response(doses, anchor_dose, anchor_log2):
    """Predict log2 folds by linearly interpolating fold excess up to a measured plateau."""
    if not isfinite(anchor_dose) or anchor_dose <= 0 or not isfinite(anchor_log2):
        raise ValueError("The positive reference dose and observed log2 fold must be finite")
    result = {}
    for dose in doses:
        if not isfinite(dose) or dose < 0:
            raise ValueError("Expected finite nonnegative doses")
        if dose == 0:
            result[dose] = 0.0
        elif dose >= anchor_dose:
            result[dose] = anchor_log2
        else:
            fraction = dose / anchor_dose
            # Mixing in linear concentration is stable after removing the larger exponent.
            scale = max(0, anchor_log2)
            result[dose] = scale + log2((1-fraction)*2**(-scale) + fraction*2**(anchor_log2-scale))
    return result

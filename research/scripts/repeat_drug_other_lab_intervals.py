"""Use independent same-compound donors to measure interval calibration across assays."""
import numpy as np


def source_offsets(measured, predictions, source_dose, target_dose):
    """Estimate a residual quantile for every supplied interval and concentration."""
    truth, values, dose = np.asarray(measured, float), np.asarray(predictions, float), np.asarray(source_dose, float)
    if (truth.ndim != 1 or dose.shape != truth.shape or values.ndim != 3
            or values.shape[0] != len(truth) or values.shape[2] != 5 or not len(truth)
            or not np.isfinite(truth).all() or not np.isfinite(values).all()
            or not np.isfinite(dose).all() or np.any(dose <= 0)
            or not np.isfinite(target_dose) or target_dose <= 0):
        raise ValueError("Expected finite matched donor outcomes, five quantiles and positive doses")
    weights = np.minimum(dose / target_dose, target_dose / dose)
    effective = weights.sum() ** 2 / (weights @ weights)
    weights = weights / weights.max()
    residuals = truth[:, None, None] - values
    order = np.argsort(residuals, axis=0, kind="stable")
    cumulative = weights[order].cumsum(axis=0)
    levels = np.array([.05, .25, .5, .75, .95])
    # At a quantile boundary, rounding the running sum must not select the next donor.
    # Independent evaluation checks the choice with exact rational concentration weights.
    precision = np.finfo(float).eps * len(weights) * weights.sum()
    index = (cumulative < weights.sum() * levels - precision).sum(axis=0)
    ordered_residuals = np.take_along_axis(residuals, order, axis=0)
    return np.take_along_axis(ordered_residuals, index[None], axis=0)[0], effective

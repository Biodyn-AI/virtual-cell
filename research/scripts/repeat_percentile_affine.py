"""Study-balanced signed combinations of relative antibody forecasts."""
import numpy as np


def historical(by_site, receiving):
    """Average training residual products within participants then equally across studies."""
    if len(by_site) < 2 or receiving not in by_site:
        raise ValueError('Specify a receiving cohort and at least one other cohort')
    return np.mean([v.mean(0) for k, v in by_site.items() if k != receiving], axis=0)


def weights(gram, predictions, reference, *, penalty=1e-6, anchor=.15):
    """Constrain the sum to one and discourage large deviations from a local reference."""
    p = predictions
    if (p.ndim != 3 or p.shape[2] != 6 or not 0 <= reference < len(p)
            or gram.shape != (len(p), len(p)) or not np.isfinite(gram).all()
            or p.shape[1] < 2 or not (p.min() >= 0 and p.max() <= 1)
            or not np.isfinite([penalty, anchor]).all() or penalty <= 0 or anchor < 0):
        raise ValueError('Require matching forecasts, source Gram matrix and positive penalty')
    # For weights summing to one, this quadratic form measures the change
    # from the anchor on the person's unlabelled cells, pooled over markers.
    delta = (p-p[reference]).reshape(len(p), -1)
    cost = gram + penalty*np.eye(len(p)) + anchor*(delta @ delta.T)/delta.shape[1]
    direction = np.linalg.solve(cost, np.ones(len(p)))
    return direction / direction.sum()


def combine(predictions, coefficients):
    """Use one set of weights for all six outputs and project to the rank range."""
    if (coefficients.shape != (len(predictions),) or not np.isfinite(coefficients).all()
            or abs(coefficients.sum()-1.) > 1.e-9):
        raise ValueError('Forecast weights must sum to one')
    return np.einsum('i,ijk->jk', coefficients, predictions).clip(0, 1)

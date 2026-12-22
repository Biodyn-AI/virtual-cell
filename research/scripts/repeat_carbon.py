"""One-step isotope-labeling forecasts with a measured companion culture."""

import numpy as np
from scipy.optimize import least_squares
from superiority_carbon_kinetics import extrapolators


def rate_map(reference_enrichment, capacity, rate):
    """Accessible pool times first-order uptake on the reference culture's labeling scale."""
    return capacity * (
        1.0 - np.power(1.0 - np.clip(reference_enrichment, 0.0, 1.0), rate)
    )


def parameter_fit(r, y, penalty, rate_only=False):
    def residual(z):
        a, k = (1.0, np.exp(z[0])) if rate_only else np.exp(z)
        return np.r_[rate_map(r, a, k) - y, penalty * z]

    dimensions = 1 if rate_only else 2
    fit = least_squares(
        residual,
        np.zeros(dimensions),
        bounds=(-2.2, 2.2),
        loss="soft_l1",
        f_scale=0.035,
    )
    if not fit.success:
        raise ValueError("Unable to fit paired uptake parameters")
    return (1.0, float(np.exp(fit.x[0]))) if rate_only else tuple(np.exp(fit.x))


def bank(times, reference, treated):
    t, r, y = map(lambda a: np.asarray(a, float), (times, reference, treated))
    if (
        t.ndim != 1
        or r.shape != t.shape
        or y.shape != (len(t) - 1,)
        or len(y) < 2
        or not np.isfinite(np.r_[t, r, y]).all()
        or t[0] < 0
        or np.any(np.diff(t) <= 0)
        or min(r.min(), y.min()) < 0
        or max(r.max(), y.max()) > 1
    ):
        raise ValueError(
            "Provide separate fractions, with only the reference extending to the last time"
        )
    # Work in enrichment; all outputs are subsequently converted back to the unlabeled fraction.
    r, y = 1 - r, 1 - y
    history = r[:-1]
    delta = y - history
    step = t[-1] - t[-2]
    ratio = step / (t[-2] - t[-3])
    forecasts = dict(
        persistence=y[-1],
        reference=r[-1],
        paired_offset=r[-1] + delta[-1],
        decaying_offset=r[-1] + delta[-1] / (1 + ratio),
        mean_offset=r[-1] + np.mean(delta),
        recent_slope=y[-1] + ratio * (y[-1] - y[-2]),
        damped_slope=y[-1] + min(1.0, ratio) * (y[-1] - y[-2]),
        proportional_enrichment=r[-1]
        * (np.dot(y, history) + 0.01)
        / (np.dot(history, history) + 0.01),
        proportional_unlabeled=1
        - (1 - r[-1])
        * (np.dot(1 - y, 1 - history) + 0.01)
        / (np.dot(1 - history, 1 - history) + 0.01),
    )
    # A local intercept and slope can correct a systematic offset or a non-unit response slope.
    x = np.stack((np.ones_like(history), history - history.mean()), axis=1)
    coeff = np.linalg.solve(x.T @ x + np.diag([0.01, 0.015]), x.T @ delta)
    forecasts["local_ridge"] = r[-1] + np.array([1.0, r[-1] - history.mean()]) @ coeff
    a, k = parameter_fit(history, y, 0.03, rate_only=True)
    forecasts["rate_only"] = rate_map(r[-1], a, k)

    def first_order(z, hours):
        return np.exp(z[0]) * (1 - np.exp(-np.exp(z[1]) * hours / t[-2]))

    pos = least_squares(
        lambda z: np.r_[first_order(z, t[:-1]) - y, 0.025 * z],
        [0.0, 0.0],
        bounds=(-3.0, 3.0),
    )
    forecasts["independent_turnover"] = first_order(pos.x, t[-1])
    if len(y) >= 3:
        previous = extrapolators(t[:-1], np.column_stack((1 - y, y)), t[-1])
        forecasts.update({f"previous_{k}": v[1] for k, v in previous.items()})
    else:
        forecasts["previous_two_stage"] = forecasts["independent_turnover"]
    physical = {}
    for pen in (0.0, 0.015, 0.05, 0.15):
        a, k = parameter_fit(history, y, pen)
        last = y[-1] - rate_map(history[-1], a, k)
        for atten in (0.0, 0.5, 1.0):
            physical[f"{pen}/{atten}"] = 1 - float(
                np.clip(rate_map(r[-1], a, k) + atten * last, 0, 1)
            )
    forecasts["unregularized_pool"] = 1 - physical["0.0/0.0"]
    forecasts["half_ridge_and_offset"] = 0.5 * (
        forecasts["local_ridge"] + forecasts["paired_offset"]
    )
    forecasts["half_reference_and_rate"] = 0.5 * (r[-1] + forecasts["rate_only"])
    return {k: float(1 - np.clip(v, 0, 1)) for k, v in forecasts.items()}, physical


def predictions(times, reference, treated, setting="0.05/0.5", generic_weights=None):
    methods, physical = bank(times, reference, treated)
    if generic_weights is not None:
        methods["historical_stack"] = float(
            sum(v * methods[k] for k, v in generic_weights.items())
        )
    methods["pool_and_rate"] = physical[setting]
    return methods

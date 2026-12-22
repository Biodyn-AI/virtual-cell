"""A shared preparatory waiting time followed by independent Erlang division clocks."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri

HOURS = np.asarray([2., 4., 6., 12.])
QUANTILES = (np.arange(24) + 0.5) / 24


def losses(survival, wait, event, through=6):
    """Likelihood of the recorded event bin or the last fully observed survival boundary."""
    grid = HOURS[HOURS <= through]
    surv = np.column_stack([np.ones(len(survival)), survival[:, :len(grid)]])
    before = np.searchsorted(grid, wait, side="left")
    completed = np.searchsorted(grid, wait, side="right")
    rows = np.arange(len(surv))
    probability = surv[rows, completed].copy()
    observed = np.asarray(event, dtype=bool) & (before < len(grid))
    j = before[observed]
    probability[observed] = surv[rows[observed], j] - surv[rows[observed], j + 1]
    return -np.log(np.clip(probability, 1e-6, 1))


def erlang_survival(scaled_time, stages):
    t = np.clip(scaled_time, 0, 400)
    total = np.ones_like(t)
    term = np.ones_like(t)
    for k in range(1, stages):
        term = term * t / k
        total += term
    return np.exp(-t) * total


def shared_preparation(query, parameters, stages, exact=False):
    """Condition the remaining sister on both the observed split and its own survival."""
    scale, common, spread, arrested, founder_effect = parameters
    age, founder, frame = query.T
    typical = np.exp(scale + founder_effect * np.clip(np.log(np.maximum(founder, 1) / 40), -2, 2))
    if common > 0:
        # Only shared delays ending before the first sister's split have positive likelihood.
        # Integrate the truncated lognormal directly so early observations retain support.
        upper = ndtr(np.log(age / (common * typical)) / spread)
        prob = np.maximum(upper[:, None] * QUANTILES, 1e-290)
        shared = common * typical[:, None] * np.exp(spread * ndtri(prob))
    else:
        shared = np.zeros((len(age), 1))
    rate = (stages / (typical * (1 - common)))[:, None]
    now = (age[:, None] - shared) * rate
    physical = erlang_survival(now, stages)
    if exact:
        # Constants in the private event density cancel between numerator and denominator.
        weight = np.power(np.maximum(now, 0), stages - 1) * np.exp(-np.clip(now, 0, 400))
    else:
        previous = now - frame[:, None] * rate
        weight = np.maximum(0, erlang_survival(previous, stages) - physical)
    denominator = np.sum(weight * (arrested + (1 - arrested) * physical), axis=1)
    future = erlang_survival(now[:, :, None] + rate[:, :, None] * HOURS, stages)
    numerator = np.sum(weight[:, :, None] * (arrested + (1 - arrested) * future), axis=1)
    return np.clip(numerator / np.maximum(denominator[:, None], 1e-290), 0, 1)


def fit_shared(train, wait, event, weights, stages=2, founder=False, ablation=""):
    start = [np.log(24.), 0.55, 0.45, 0.05, 0]
    bounds = [(np.log(4), np.log(100)), (0., 0.97), (0.12, 1.3), (0., 0.65), (-0.8, 0.8)]
    if not founder or ablation == "no_founder":
        bounds[4] = (0., 0.)
    if ablation == "independent":
        bounds[1] = (0., 0.)
        bounds[2] = (start[2], start[2])
    if ablation == "no_long_lived":
        bounds[3] = (0., 0.)
    exact = ablation == "exact_first_clock"

    def objective(parameters):
        s = shared_preparation(train, parameters, stages, exact)
        return np.average(losses(s, wait, event), weights=weights) + 0.001 * parameters[4]**2

    fit = minimize(objective, start, bounds=bounds, method="L-BFGS-B", options={"maxiter": 70})
    if not np.all(np.isfinite(fit.x)) or not np.isfinite(fit.fun):
        raise ValueError("Nonfinite shared-clock calibration")
    return fit.x


def conditional_frailty(age, scale, shape, variance):
    """Gamma frailty posterior after one sister splits and the other reaches the landmark."""
    h0 = (age[:, None] / scale) ** shape
    h1 = ((age[:, None] + HOURS) / scale) ** shape
    if variance <= 1e-8:
        return np.exp(-h1 + h0)
    k = 1 / variance
    return np.exp(-(k + 1) * np.log1p((h1 - h0) / (k + 2*h0)))

"""Forecast the next division from observed phases and elapsed hours in the present phase."""

import argparse
import functools
import json

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtri, ndtri_exp
from scipy.stats import qmc

# The same low-discrepancy draws are used throughout, including in source validation.
UNIFORM = qmc.Sobol(3, scramble=True, seed=510).random_base2(10)
NORMAL = ndtri(UNIFORM)


def landmarks(durations):
    ends = np.cumsum(durations)
    for t in np.arange(2.0, ends[-1] - 1e-7, 2.0):
        stage = np.searchsorted(ends, t + 1e-7, side="right")
        elapsed = max(0.0, t - (ends[stage - 1] if stage else 0.0))
        yield tuple(durations[:stage]), elapsed, int(ends[-1] <= t + 2 + 1e-7)


def duration_model(groups, mixture, correlation):
    components = list(groups.values()) if mixture else [np.concatenate(list(groups.values()))]
    fitted = []
    for phases in components:
        logs = np.log(phases)
        cov = np.cov(logs.T)
        cov = correlation * cov + (1 - correlation) * np.diag(np.diag(cov))
        # Tiny diagonal term also handles synthetic perfectly correlated phase inputs.
        cov += np.eye(3) * 1e-9
        fitted.append((tuple(logs.mean(axis=0)), tuple(map(tuple, cov))))
    return tuple(fitted)


@functools.lru_cache(maxsize=1000)
def _conditioning(component, stage):
    mu, cov = map(np.asarray, component)
    prev = cov[:stage, :stage]
    inverse = np.linalg.inv(prev)
    regression = cov[stage:, :stage] @ inverse
    residual = cov[stage:, stage:] - regression @ cov[:stage, stage:]
    sigma = np.sqrt(residual[0, 0])
    future_loading = residual[1:, 0] / sigma
    remainder = residual[1:, 1:] - np.outer(future_loading, future_loading)
    future_noise = NORMAL[:, 1 : 3 - stage] @ np.linalg.cholesky(remainder).T
    return mu, inverse, np.linalg.slogdet(prev)[1], regression, sigma, future_loading, future_noise


def division_probability(model, completed, elapsed, horizon=2.0):
    """Integrate source clocks conditional on known phase exits and survival to now."""
    completed = np.asarray(completed, dtype=float)
    stage = len(completed)
    if (
        stage > 2
        or np.any(completed <= 0)
        or elapsed < 0
        or horizon <= 0
        or not np.isfinite(np.r_[completed, elapsed, horizon]).all()
    ):
        raise ValueError(
            "Supply zero to two positive completed phase durations and a nonnegative current age."
        )
    weights, probabilities = [], []
    for component in model:
        mu, inv, logdet, regression, sigma, loading, noise = _conditioning(component, stage)
        centered = np.log(completed) - mu[:stage]
        projected = mu[stage:] + regression @ centered
        logsf = 0.0 if elapsed == 0 else log_ndtr((projected[0] - np.log(elapsed)) / sigma)
        weights.append(-0.5 * (centered @ inv @ centered + logdet) + logsf)
        if stage == 2:
            logsf_end = log_ndtr((projected[0] - np.log(elapsed + horizon)) / sigma)
            probabilities.append(-np.expm1(logsf_end - logsf))
        else:
            # Conditional draws of the current phase always survive through its observed age.
            z = -ndtri_exp(np.log(UNIFORM[:, 0]) + logsf)
            current = np.exp(projected[0] + sigma * z)
            future = np.exp(projected[1:] + z[:, None] * loading + noise).sum(axis=1)
            probabilities.append(np.mean(current + future <= elapsed + horizon))
    return float(np.clip(np.exp(weights - logsumexp(weights)) @ probabilities, 0, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze", help="Source-only JSON weights produced by the benchmark")
    parser.add_argument("--elapsed", required=True, type=float, help="Hours in the current phase")
    parser.add_argument(
        "--completed",
        nargs="*",
        default=[],
        type=float,
        help="Previously completed G1 and S durations, in order",
    )
    args = parser.parse_args()
    with open(args.freeze) as stream:
        stored = json.load(stream)
    model = tuple((tuple(mu), tuple(map(tuple, cov))) for mu, cov in stored["selected_model"])
    print(
        json.dumps(
            {"two_hour_division_probability": division_probability(model, args.completed, args.elapsed)}
        )
    )

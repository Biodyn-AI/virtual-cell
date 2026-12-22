"""Estimate nuclear p53 levels from a measured history with damped covariance functions."""
import io
import itertools
import sys
import numpy as np


def kernel(length, period, decay, fraction, noise):
    """Return observation covariance and cross-covariance with a three-step forecast."""
    times = np.arange(length)
    distance = abs(times[:, None] - times)
    ahead = length + 2 - times

    def correlation(lag):
        rate = np.sqrt(3) * lag / (18 if period else decay)
        slow = (1 + rate) * np.exp(-rate)
        if not period:
            return slow
        cycle = np.exp(-lag / decay) * np.cos(2 * np.pi * lag / period)
        return (1 - fraction) * slow + fraction * cycle

    return correlation(distance) + noise * np.eye(length), correlation(ahead)


def conditional(observations, covariance, future):
    """Integrate an unknown common variance and estimate each trace's constant level."""
    length = observations.shape[1]
    units = np.ones(length)
    precision = np.linalg.solve(covariance, np.eye(length))
    coefficient = precision @ units
    information = coefficient.sum()
    # Subtracting the first reading avoids cancellation for large instrumental offsets.
    centered = observations - observations[:, :1]
    level = (centered @ coefficient) / information
    residual = centered - level[:, None]
    error = np.einsum("ij,ij->i", residual @ precision, residual) / (length - 1)
    estimate = observations[:, 0] + level + residual @ (precision @ future)
    # A constant trace gives the same forecast for every kernel and supplies no shape evidence.
    score = np.zeros(len(estimate))
    varying = error > 0
    score[varying] = -.5 * ((length - 1) * np.log(error[varying])
                            + np.linalg.slogdet(covariance)[1] + np.log(information))
    return estimate, score


def forecast(observations, fields):
    nonperiodic = [(0, length, 0, noise) for length, noise in itertools.product((3, 6, 12, 24), (.02, .12))]
    periodic = list(itertools.product((5, 7, 9, 12), (5, 12, 30), (.35, .8), (.02, .12)))
    estimates, evidence = [], []
    for parameters in nonperiodic + periodic:
        covariance, future = kernel(observations.shape[1], *parameters)
        estimate, score = conditional(observations, covariance, future)
        estimates.append(estimate)
        evidence.append(score)
    means = np.column_stack(estimates)
    local = np.column_stack(evidence)
    local -= local.mean(axis=1, keepdims=True)
    pooled = np.empty_like(local)
    for field in np.unique(fields):
        rows = fields == field
        pooled[rows] = local[rows].mean(axis=0)
    # These are priors over families. A larger parameter grid receives the same total mass.
    log_prior = np.r_[np.full(len(nonperiodic), -np.log(len(nonperiodic))),
                      np.full(len(periodic), -np.log(len(periodic)))]
    families = {"smooth": slice(0, len(nonperiodic)), "cycle": slice(len(nonperiodic), None), "mixed": slice(None)}
    predictions = {}
    for family, cols in families.items():
        for label, scores in (("cell", local), ("cell_field", local + pooled), ("field", pooled)):
            log_weight = scores[:, cols] + log_prior[cols]
            weight = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
            predictions[f"{family}_{label}"] = np.sum(weight * means[:, cols], axis=1) / weight.sum(axis=1)
    return predictions


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as history:
        predictions = forecast(history["early"], history["field"])
        stream = io.BytesIO()
        np.savez_compressed(stream, ids=history["ids"], names=np.array(list(predictions)),
                            values=np.column_stack(list(predictions.values())))
    sys.stdout.buffer.write(stream.getvalue())

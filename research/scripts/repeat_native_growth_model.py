"""Estimate density feedback from within-culture hourly growth and calibrate only on the prefix."""

from itertools import product

import numpy as np


def slope(values, times):
    centered = times - np.mean(times)
    return (values @ centered) / np.dot(centered, centered)


def rate_feedback(values, horizons, drift, elapsed, mode, pool):
    """Fit density dependence on actual 3-hour increments after removing each well's mean."""
    log_values = np.log2(values + 1)
    lag = min(3, values.shape[1] - 1)
    output = np.empty(len(values))
    for group in np.unique(pool):
        rows = np.flatnonzero(pool == group)
        local = values[rows]
        scale = np.maximum(1, np.median(local))
        earlier = (local[:, :-lag] + 1) / scale
        rates = (log_values[rows, lag:] - log_values[rows, :-lag]) / lag
        support = np.log2(earlier) if mode == "gompertz" else earlier
        centered = support - support.mean(1, keepdims=True)
        centered_rates = rates - rates.mean(1, keepdims=True)
        # Ridge on a dimensionless concentration prevents flat trajectories producing huge rates.
        denom = np.sum(centered**2) + 0.02 * rows.size
        beta = np.clip(-np.sum(centered * centered_rates) / denom, 0, 0.5)
        reference = np.mean((local[:, -min(12, elapsed) :] + 1) / scale, axis=1)
        if mode == "gompertz":
            reference = np.log2(reference)
        current = log_values[rows, -1].copy()
        for _ in range(horizons):
            density = np.exp2(current) / scale
            if mode == "gompertz":
                density = np.log2(density)
            current += np.clip(drift[rows] - beta * (density - reference), -1.0, 1.0)
            current = np.maximum(0, current)
        output[rows] = current - log_values[rows, -1]
    return output


def fundamental(values, dates, lines, horizon=12):
    values = np.asarray(values, float)
    if (
        values.ndim != 2
        or values.shape[1] < 4
        or not np.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError(
            "A finite, nonnegative hourly prefix of at least four clocks is required"
        )
    if len(dates) != len(values) or len(lines) != len(values):
        raise ValueError("Physical identifiers and trajectories differ")
    log_values = np.log2(values + 1)
    last = log_values[:, -1]
    elapsed = values.shape[1] - 1
    answer = {"empirical/hold": np.zeros(len(values))}
    for width in (3, 6, 12, 24):
        span = min(width, elapsed)
        times = np.arange(-span, 1.0)
        window = values[:, -span - 1 :]
        nested = np.log2(window + 1)
        rate = slope(nested, times)
        answer[f"empirical/log_rate_{width}"] = horizon * rate
        answer[f"empirical/smoothed_origin_{width}"] = (
            nested.mean(1) + rate * (horizon - times.mean()) - last
        )
        linear = np.maximum(0, window[:, -1] + horizon * slope(window, times))
        answer[f"empirical/linear_count_{width}"] = np.log2(linear + 1) - last
        answer[f"empirical/endpoint_{width}"] = horizon / span * (last - nested[:, 0])
    rate = answer["empirical/log_rate_12"] / horizon
    answer["empirical/recent_log"] = horizon * rate
    date_line = np.array([f"{d}/{s}" for d, s in zip(dates, lines, strict=True)])
    for name, pool in (
        ("individual", np.arange(len(values))),
        ("date_line", date_line),
        ("line", lines),
        ("site", np.zeros(len(values), int)),
    ):
        for mode in ("logistic", "gompertz"):
            answer[f"kinetic/{mode}_{name}"] = rate_feedback(
                values, horizon, rate, elapsed, mode, pool
            )
        joint = np.empty(len(values))
        nearest = np.empty(len(values))
        for code in np.unique(pool):
            ix = np.flatnonzero(pool == code)
            for i in ix:
                peers = ix[ix != i]
                if not len(peers):
                    peers = ix
                joint[i] = np.median(rate[peers])
                closest = peers[
                    np.argsort(abs(last[peers] - last[i]), kind="stable")[:5]
                ]
                nearest[i] = np.median(rate[closest])
        answer[f"empirical/age_rate_{name}"] = horizon * joint
        answer[f"empirical/nearest_density_{name}"] = horizon * nearest
    return answer


def choose(errors):
    """Equal-weight the earlier landmarks; break genuine ties by declaration order."""
    return min(errors, key=lambda k: float(np.mean(np.abs(errors[k]))))


def issue(values, dates, lines):
    values, dates, lines = np.asarray(values), np.asarray(dates), np.asarray(lines)
    if values.shape[1] != 25:
        raise ValueError("Exactly the 25 hourly counts through 24 hours are required")
    cutoffs = (6, 8, 10, 12)
    all_rules = [fundamental(values[:, : c + 1], dates, lines) for c in (*cutoffs, 24)]
    native = all_rules[-1].copy()
    truth = np.stack(
        [np.log2((values[:, c + 12] + 1) / (values[:, c] + 1)) for c in cutoffs]
    )
    # At each inner origin, compare a real three-hour prediction ending at that origin.
    # This gives every candidate an observable estimate of calibration bias.
    short_rules = [
        fundamental(values[:, : c - 2], dates, lines, horizon=3) for c in cutoffs
    ]
    short_truth = np.stack(
        [np.log2((values[:, c] + 1) / (values[:, c - 3] + 1)) for c in cutoffs]
    )
    short_error = {
        k: 4 * (np.stack([r[k] for r in short_rules]) - short_truth) for k in native
    }
    peers_by_well = []
    for i, line in enumerate(lines):
        peers = np.flatnonzero((lines == line) & (np.arange(len(lines)) != i))
        if not len(peers):
            peers = np.flatnonzero(np.arange(len(lines)) != i)
        peers_by_well.append(peers)
    generic_errors = {
        k: np.stack([r[k] for r in all_rules[:-1]]) - truth for k in native
    }
    # For every prospective group the selector sees only the other groups' hindcast errors.
    # A singleton falls back to its uncalibrated best-defined local kinetic procedure.
    info = {"max_selection_hour": 24, "calibration_cutoffs": cutoffs, "choices": []}
    variants = {
        "capacity_plus_calibrated_drift": ("kinetic/logistic_date_line", True),
        "without_capacity": ("empirical/age_rate_date_line", True),
        "without_peer_capacity": ("kinetic/logistic_individual", True),
        "without_bias": ("kinetic/logistic_date_line", False),
    }
    for name in [*variants, "empirical_selected", "calibrated_empirical_selected"]:
        native["adaptive/" + name] = np.zeros(len(values))
    components = tuple(product((0.25, 0.5, 0.75, 1.0), (0.0, 0.5, 1.0)))
    local = "empirical/smoothed_origin_12"
    for i, peers in enumerate(peers_by_well):
        selections = {}
        for variant, (capacity, correct_bias) in variants.items():
            forecasts = {}
            for weight, calibration in components:
                if not correct_bias and calibration != 0:
                    continue
                method = (weight, calibration)
                error = (
                    weight * generic_errors[capacity]
                    + (1 - weight) * generic_errors[local]
                )
                mu = np.zeros((len(cutoffs), 1))
                if len(peers):
                    bias = (
                        weight * short_error[capacity]
                        + (1 - weight) * short_error[local]
                    )
                    mu = calibration * np.median(bias[:, peers], axis=1, keepdims=True)
                forecasts[method] = (
                    error[:, peers] - mu if len(peers) else np.zeros((1, 1))
                )
            selected = choose(forecasts) if len(peers) else (1.0, 0.0)
            weight, calibration = selected
            raw = (
                weight * all_rules[-1][capacity][i]
                + (1 - weight) * all_rules[-1][local][i]
            )
            error = (
                weight * generic_errors[capacity] + (1 - weight) * generic_errors[local]
            )
            bias = float(np.median(error[:, peers])) if len(peers) else 0.0
            native["adaptive/" + variant][i] = raw - calibration * bias
            selections[variant] = list(selected)
        candidates = {
            k: v[:, peers]
            for k, v in generic_errors.items()
            if k.startswith("empirical/")
        }
        chosen = choose(candidates) if len(peers) else local
        native["adaptive/empirical_selected"][i] = native[chosen][i]
        bias = float(np.median(generic_errors[chosen][:, peers])) if len(peers) else 0.0
        native["adaptive/calibrated_empirical_selected"][i] = native[chosen][i] - bias
        info["choices"].append(
            {
                "row": i,
                "other_groups": len(peers),
                "empirical": chosen,
                "choices": selections,
            }
        )
    minimum = -np.log2(values[:, -1] + 1)
    return {k: np.maximum(minimum, v) for k, v in native.items()}, info

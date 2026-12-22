"""Estimate changes in twelve-hour growth rates using five observed nuclear counts."""

import numpy as np

DECAYS = (0.5, 0.25, 0.75, 0.9, 0.0, 1.0)


def basis(decay, n):
    if not 0 <= decay <= 1:
        raise ValueError("Invalid relaxation parameter")
    # Equivalent to an intercept plus a decaying transient. This parameterization stays finite
    # at decay=1, where successive twelve-hour growth increments change by a constant amount.
    return np.r_[0.0, np.cumsum(decay ** np.arange(n - 1))]


def coefficients(prefix, decay, ridge):
    x = np.asarray(prefix, float)
    if x.ndim != 2 or x.shape[1] < 3 or not np.isfinite(x).all():
        raise ValueError("Require finite early trajectories with at least three clocks")
    velocity = np.diff(x, axis=1)
    times = basis(decay, velocity.shape[1])
    center = times.mean()
    slope = (velocity @ (times - center)) / (np.sum((times - center) ** 2) + ridge)
    return velocity.mean(axis=1) - slope * center, slope


def trajectory(prefix, decay, ridge):
    if ridge < 0:
        raise ValueError("Negative regularization")
    base, slope = coefficients(prefix, decay, ridge)
    future = basis(decay, prefix.shape[1] + 1)[-2:]
    return 2 * base + slope * future.sum()


def choose_decay(prefix):
    scores = []
    velocity = np.diff(prefix, axis=1)
    for decay in DECAYS:
        a, b = coefficients(prefix, decay, 0.0)
        fitted = a[:, None] + b[:, None] * basis(decay, velocity.shape[1])
        scores.append(np.median(np.mean((velocity - fitted) ** 2, axis=1)))
    return DECAYS[int(np.argmin(scores))]


def bank(prefix, units, drugs, doses):
    x = np.asarray(prefix, float)
    if x.ndim != 2 or x.shape[1] != 5 or not np.isfinite(x).all():
        raise ValueError("Require five finite measured clocks")
    last = x[:, -1] - x[:, -3]
    recent = 2 * (x[:, -1] - x[:, -2])
    first = x[:, 2] - x[:, 0]
    out = {
        "unchanged": np.zeros(len(x)),
        "last_day": last,
        "last_12h": recent,
        "early_two_days": (last + first) / 2,
        "half_previous_acceleration": last + 0.5 * (last - first),
        "continue_acceleration": last + (last - first),
    }
    # Project the two most recent raw count increments as a comparison on the absolute scale.
    out["last_absolute"] = (
        np.log2(np.maximum(1, 2 * np.exp2(x[:, -1]) - np.exp2(x[:, -3]))) - x[:, -1]
    )
    for q in DECAYS:
        for ridge in (0.0, 0.5):
            out[f"decay_{q}_ridge_{ridge}"] = trajectory(x, q, ridge)
    reports = {}
    for unit in np.unique(units):
        mask = units == unit
        z = x[mask]
        q = choose_decay(z)
        reports[str(unit)] = {"histories": len(z), "selected_decay": q}
        for name, value in [
            ("panel_relaxation", trajectory(z, q, 0.0)),
            ("panel_ridge", trajectory(z, q, 0.5)),
        ]:
            out.setdefault(name, np.empty(len(x)))[mask] = value
        # The 24-to-48-hour growth was observable before issue. Choose the trend persistence
        # that could best have predicted this earlier day from the three clocks through hour 24.
        early = z[:, :3]
        known = z[:, 4] - z[:, 2]
        anchors = {f"decay_{h}": trajectory(early, h, 0.5) for h in DECAYS}
        anchors["last_day"] = early[:, 2] - early[:, 0]
        compounds = drugs[mask]
        losses = {
            k: float(
                np.mean(
                    [
                        np.mean(abs(v[compounds == drug] - known[compounds == drug]))
                        for drug in np.unique(compounds)
                    ]
                )
            )
            for k, v in anchors.items()
        }
        picked = min(losses, key=losses.get)
        if picked == "last_day":
            pred = last[mask]
        else:
            pred = trajectory(z, float(picked.split("_")[1]), 0.5)
        out.setdefault("earlier_day_selection", np.empty(len(x)))[mask] = pred
        reports[str(unit)]["earlier_day_choice"] = picked
        # Control-relative growth and plate-wide changes offer a forecast when each treatment
        # has few independent early observations. Both branches use only the five measured clocks.
        control = doses[mask] == 0
        if control.any():
            c = np.median(z[control], axis=0, keepdims=True)
            cref = float(trajectory(c, choose_decay(z[control]), 0.5)[0])
            corrected = trajectory(z - c, choose_decay(z - c), 0.5) + cref
            # A common late shift is learned from the observed control trajectory, not future controls.
            shifted = last[mask] + cref - (c[0, 4] - c[0, 2])
        else:
            corrected = shifted = trajectory(z, q, 0.5)
        out.setdefault("control_relative", np.empty(len(x)))[mask] = corrected
        out.setdefault("control_common_shift", np.empty(len(x)))[mask] = shifted
    out["relaxation_and_recent"] = 0.5 * (out["panel_ridge"] + last)
    out["relaxation_and_common_shift"] = 0.5 * (
        out["panel_ridge"] + out["control_common_shift"]
    )
    return out, reports

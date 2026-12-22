"""Estimate early density dependence from physically matched untreated wells."""

import numpy as np
import pandas as pd

GROUP = ["site", "plate", "line", "drug", "dose"]
PHYSICAL = ["site", "plate", "line", "background", "acquisition"]


def identify_density(before, after):
    """Estimate logistic reciprocal and Gompertz log slopes across untreated starting densities."""
    a, b = np.asarray(before, float), np.asarray(after, float)
    if (
        a.shape != b.shape
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or (a <= 0).any()
        or (b <= 0).any()
    ):
        raise ValueError("Controls require paired finite positive offset counts")
    if len(a) < 4 or np.ptp(a) <= 0.01 * np.median(a):
        return 0.0, 1.0, 0
    # Sorting and pairwise median slopes downweight single unusually bright or sparse wells.
    left, right = np.triu_indices(len(a), 1)
    enough = abs(a[left] - a[right]) > 0.01 * np.median(a)
    if not enough.any():
        return 0.0, 1.0, 0
    lo, hi = left[enough], right[enough]
    reciprocal = a / b
    slope = np.median((reciprocal[hi] - reciprocal[lo]) / (a[hi] - a[lo]))
    log_slope = np.median(np.log(b[hi] / b[lo]) / np.log(a[hi] / a[lo]))
    # A nonnegative basal reciprocal multiplier and nonnegative crowding enforce physical bounds.
    slope = np.clip(slope, 0.0, np.median(1 / b))
    return float(slope), float(np.clip(log_slope, 0.0, 1.0)), len(a)


def density_forecasts(early):
    if any("72" in name for name in early):
        raise ValueError("A 72-hour field is unavailable at inference")
    if (
        early[PHYSICAL + ["well", "drug", "dose"]].isna().any().any()
        or early.duplicated(PHYSICAL + ["well"]).any()
    ):
        raise ValueError("Missing or repeated physical identity")
    counts = early[["count24", "count48"]].to_numpy(float)
    if (counts < 0).any() or not np.isfinite(counts).all():
        raise ValueError("Counts must be finite and nonnegative")
    if early.empty:
        raise ValueError("An early panel needs at least one well")
    rows = []
    for _, wells in early.groupby(PHYSICAL):
        c = wells[wells.dose.eq(0)]
        slope, power, n = identify_density(c.count24 + 1, c.count48 + 1)
        for key, q in wells.groupby(GROUP):
            a, b = q[["count24", "count48"]].mean().to_numpy() + 1
            base = np.log2(b / a)
            # If reciprocal growth obeys a/b = intercept + slope*a, the next ratio
            # b/c is a/b + slope*(b-a). Limit extrapolation to a nonnegative drug intercept.
            local_slope = min(slope, 1 / b)
            logistic = -np.log2(a / b + local_slope * (b - a))
            credibility = max(0, n - 2) / (n + 2)
            estimates = {
                "early_rate": base,
                "control_logistic": logistic,
                "control_gompertz": power * base,
                "shrunk_logistic": base + credibility * (logistic - base),
                "shrunk_gompertz": base + credibility * (power - 1) * base,
            }
            rows.append(
                {
                    **dict(zip(GROUP, key)),
                    "count48": b - 1,
                    "n": len(q),
                    "control_wells": n,
                    **{name: b * np.exp2(change) for name, change in estimates.items()},
                }
            )
    physical = pd.DataFrame(rows)
    estimates = list(estimates)
    for name in estimates + ["count48"]:
        physical[name] *= physical.n
    agg = physical.groupby(GROUP, as_index=False).sum(numeric_only=True)
    for name in estimates:
        agg[name] = np.log2(agg[name] / (agg.count48 + agg.n))
    return agg[GROUP + ["control_wells"] + estimates]

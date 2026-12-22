"""Standard individual growth curves and kernel nuclear-count trajectory comparators."""

import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from repeat_dense_growth import CLOCKS
from repeat_dense_growth_fit import FOLDS, read_csv, save_parts


def kernel(x, length, noise, linear):
    times = np.arange(x.shape[1], dtype=float)
    center = times.mean()
    slope = (
        (
            (x - x.mean(axis=1, keepdims=True))
            @ (times - center)
            / np.sum((times - center) ** 2)
        )
        if linear
        else np.zeros(len(x))
    )
    trend = x.mean(axis=1, keepdims=True) + slope[:, None] * (times - center)
    covariance = lambda d: (1 + np.sqrt(3) * d / length) * np.exp(
        -np.sqrt(3) * d / length
    )
    system = covariance(abs(times[:, None] - times)) + noise * np.eye(len(times))
    last = times[-1] + 2
    tail = covariance(last - times)
    return (
        trend[:, -1]
        + slope * 2
        + (x - trend) @ np.linalg.solve(system, tail)
        - x[:, -1]
    )


def standard_curves(counts):
    logs = np.log2(counts + 1)
    out = {}
    t = np.arange(logs.shape[1], dtype=float)
    fitted = {k: [] for k in ("free_logistic", "free_gompertz")}
    for row in logs:
        # Positive rates relax toward a free asymptote on either side of the starting count.
        for rule in fitted:

            def project(p, clocks):
                lo, cap, rate = p
                if rule == "free_gompertz":
                    return cap + (lo - cap) * np.exp(-rate * clocks)
                z = 2 ** (-cap) + (2 ** (-lo) - 2 ** (-cap)) * np.exp(-rate * clocks)
                return -np.log2(z)

            bounds = (
                [max(-2, row[0] - 2), max(-2, row.min() - 4), 0.01],
                [row[0] + 2, row.max() + 5, 3.0],
            )
            initial = [
                row[0],
                np.clip(2 * row[-1] - row[0], bounds[0][1] + 0.01, bounds[1][1] - 0.01),
                0.2,
            ]
            fit = least_squares(
                lambda p: project(p, t) - row, initial, bounds=bounds, max_nfev=70
            )
            fitted[rule].append(float(project(fit.x, 6) - row[-1]))
    for k, v in fitted.items():
        out["curve/" + k] = np.array(v)
    for length in (1.0, 2.0, 4.0):
        for noise in (0.01, 0.2):
            for linear in (False, True):
                name = f"curve/matern_{length}_{noise}/" + (
                    "line" if linear else "level"
                )
                out[name] = kernel(logs, length, noise, linear)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("source", type=Path)
    args = cli.parse_args()
    groups = read_csv(args.source / "target_groups.csv")
    for f in ("london", "cote", "burnette"):
        g = groups[groups.site.eq(FOLDS[f])]
        dest = args.stage / "parts" / (f + "_trajectory.npz")
        if not dest.exists():
            save_parts(dest, g.group_id, standard_curves(g[CLOCKS].to_numpy()))
        print(f, len(g), flush=True)

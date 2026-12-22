"""Cross-check Curie's original deterministic model using six conserved active fractions."""

import json
import sys

import numpy as np
from scipy.integrate import solve_ivp

DURATIONS = (50, 100, 150, 200, 300, 500, 700, 800, 1000, 1500, 2000)


def active_derivative(y, p, light):
    # With the published input, active EGF receptor remains zero, phosphatase
    # and kinase stay at one, and each modified plus unmodified pair sums to one.
    reporter, ras, raf, mek, erk, feedback = y

    def saturating(rate, substrate, half):
        return rate * substrate / (half + substrate)

    return np.array(
        [
            saturating(p[20] * erk, 1 - reporter, p[21])
            + p[27] * (1 - reporter)
            - p[28] * reporter,
            saturating(light, 1 - ras, p[5]) - saturating(p[6], ras, p[7]),
            saturating(p[8] * ras, 1 - raf, p[9])
            - saturating(p[22] * feedback + p[10], raf, p[11]),
            saturating(p[12] * raf, 1 - mek, p[13]) - saturating(p[14], mek, p[15]),
            saturating(p[16] * mek, 1 - erk, p[17]) - saturating(p[18], erk, p[19]),
            saturating(p[23] * erk, 1 - feedback, p[24])
            - saturating(p[25], feedback, p[26]),
        ]
    )


def trajectory(p, intensity, method):
    y = np.array([0.7 / 1.7, 0.0, 0.0, 0.0, 0.0, 0.0])
    reporter = [y[0]]
    # The publisher specifies 0 < t < 1 + interval_stim and interval_stim = 5.
    # Split the integration at that discontinuity so neither numerical solver skips it.
    for left, right, driving in ((0, 6, intensity), (6, 39, 0.0)):
        step = solve_ivp(
            lambda t, state, driving=driving: active_derivative(state, p, driving),
            (left, right),
            y,
            method=method,
            t_eval=np.arange(left + 1, right + 1),
            rtol=2e-10,
            atol=1e-12,
        )
        if not step.success or not np.isfinite(step.y).all():
            raise ValueError(f"{method} failed on the exact published input")
        y = step.y[:, -1]
        reporter.extend(step.y[0])
    nuclear = 1 - np.asarray(reporter)
    return np.log2(nuclear[0] / nuclear)


def model_parameters(posterior):
    # The released final row has 31 entries. The published derivative references
    # entries 1–29 and CORE overrides basal phosphorylation from the resting ratio.
    values = np.asarray(posterior, float)
    if values.shape not in ((29,), (31,)) or not np.isfinite(values).all():
        raise ValueError("Invalid released parameter row")
    p = values[:29].copy()
    p[27] = 0.7 * p[28]
    return p


if __name__ == "__main__":
    p = model_parameters(json.load(sys.stdin))
    curves = {}
    for duration in DURATIONS:
        light = 0.1 * duration * 1000 / (1000 + duration)
        curves[duration] = {
            m: trajectory(p, light, m).tolist() for m in ("BDF", "Radau")
        }
    worst = max(
        float(np.max(np.abs(np.subtract(v["BDF"], v["Radau"]))))
        for v in curves.values()
    )
    if worst > 2e-6:
        raise ValueError(f"Stiff solvers disagree by {worst}")
    print(
        json.dumps(
            {"curves": curves, "max_abs_solver_difference": worst}, allow_nan=False
        )
    )

"""Established Cox landmark comparators for the same receiving histories and labels."""

import argparse
import json
from pathlib import Path
import numpy as np
from statsmodels.duration.hazard_regression import PHReg
from repeat_dynamics_data import visits
from repeat_dynamics_maternal_data import extended_visits
from repeat_dynamics_study import sha


def risk_records(pairs):
    x, _, ii = (extended_visits if pairs.shape[1] == 5 else visits)(pairs)
    row, side, age = ii.T
    duration = pairs[row, 2 * side] - age
    observed = (pairs[row, 2 * side + 1] > 0) & (duration <= 6)
    return x, np.minimum(6, duration), observed.astype(float)


def design(x):
    age = x[:, 0] / 24.0
    known = np.isfinite(x[:, 1])
    lag = np.where(known, (x[:, 0] - x[:, 1]) / 12, 0.0)
    cols = [age, age**2, known, lag, lag**2, known * age, lag * age]
    if x.shape[1] == 3:
        mom = np.where(np.isfinite(x[:, 2]), np.log(np.maximum(1, x[:, 2]) / 24), 0.0)
        cols.extend((np.isfinite(x[:, 2]), mom, mom * age, mom * known))
    return np.column_stack(cols)


def predict(pairs, query):
    x, t, e = risk_records(pairs)
    z, q = design(x), design(query)
    mu = z.mean(0)
    sd = z.std(0)
    keep = sd > 1e-5
    z, q = (arr[:, keep] - mu[keep] for arr in (z, q))
    z /= sd[keep]
    q /= sd[keep]
    out = {"zero": np.zeros(len(q))}
    event_times = np.unique(t[e > 0])

    def probability(coef):
        risk = np.exp(np.clip(z @ coef, -20, 20))
        cumulative = sum(
            np.sum((e > 0) & (t == u)) / risk[t >= u].sum() for u in event_times
        )
        return -np.expm1(-cumulative * np.exp(np.clip(q @ coef, -20, 20)))

    null = np.zeros(z.shape[1])
    out["constant_rate"] = probability(null)
    for penalty in (0.003, 0.03, 0.3):
        coef = (
            PHReg(t, z, status=e, ties="breslow")
            .fit_regularized(alpha=penalty, L1_wt=0, maxiter=180)
            .params
            if e.sum() >= 4
            else null
        )
        out[f"cox_{penalty}"] = probability(coef)
    return out


def freeze(folder):
    plan = json.loads((folder / "maternal_cohorts.json").read_text())
    row = {}
    for panel in ["hct", "tet", *["maternal_" + p for p in plan]]:
        inputs = folder / f"{panel}_inputs.npz"
        dest = folder / f"{panel}_survival_forecasts.npz"
        with np.load(inputs) as d:
            bank = predict(d["cal_pairs"], d["x"])
            if not all(np.isfinite(v).all() for v in bank.values()):
                raise ValueError("Nonfinite survival probability")
            np.savez_compressed(
                dest,
                methods=np.array(list(bank)),
                probabilities=np.stack(list(bank.values())).astype("f4"),
                keys=d["keys"],
            )
        row[panel] = dict(inputs=sha(inputs), forecasts=sha(dest))
        print(panel, "frozen", flush=True)
    (folder / "survival_seal.json").write_text(json.dumps(row, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    freeze(args.folder)

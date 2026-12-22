"""Test whether a shared change of turnover or dilution rate generalizes across calibration proteins."""

import argparse
import warnings
from pathlib import Path

import numpy as np
from repeat_turnover_perturbation import (
    NOMINEE,
    ORIGINAL,
    SITES,
    kinetic_bank,
    pair_rows,
    ridge,
)
from repeat_turnover_recovery_weights import gene_folds
from repeat_turnover_sparse_source import save_json
from scipy.optimize import differential_evolution
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer


def fit_map(q, y, test, mode):
    limits = {
        "both": [(-2, 2), (0.1, 5)],
        "rate": [(0, 0), (0.1, 5)],
        "offset": [(-2, 2), (1, 1)],
    }[mode]

    def delta(x, theta):
        return np.clip(np.exp(theta[0]) * x ** theta[1], 0, 1) - x

    fit = differential_evolution(
        lambda theta: np.mean(abs(delta(q, theta) - y)),
        limits,
        seed=45,
        tol=1e-10,
        polish=True,
    )
    return delta(test, fit.x), fit.x.tolist()


def baseline(q, y, fit, folds):
    x = np.zeros(len(y))

    def predict(train, query):
        return (
            IsotonicRegression(out_of_bounds="clip")
            .fit(q[train], y[train])
            .predict(q[query])
        )

    for f in np.unique(folds[fit]):
        take = fit & (folds == f)
        x[take] = predict(fit & ~take, take)
    x[~fit] = predict(fit, ~fit)
    return x


def screen(early, late, ids):
    med = np.nanmedian(early, axis=2)
    level = np.nanmedian(late, axis=2)
    target = level[:, 1] - level[:, 0]
    dx = med[:, 1] - med[:, 0]
    outer = gene_folds(ids, "paired-retention-F45", 4)
    inner = gene_folds(ids, "within-F45-control-isotonic", 4)
    count = np.isfinite(early).sum(2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sample_var = np.nanvar(early, axis=2, ddof=1)
    predictions = {}
    pars = []
    for f in range(4):
        fit = outer != f
        held = ~fit
        raw, settings = kinetic_bank(early, np.where(fit[:, None], level, np.nan), fit)
        q = baseline(med[:, 0], level[:, 0], fit, inner)
        noise = (
            np.where(
                np.isfinite(sample_var), sample_var, settings["pooled_arm_variances"]
            )
            * np.pi
            / (2 * count)
        )
        compact = np.c_[med, dx, count, noise]
        full = np.c_[compact, q]
        bank = {
            "constant": np.full(held.sum(), np.median(target[fit])),
            "identity": np.zeros(held.sum()),
            "original_kinetics": raw[NOMINEE][held],
        }
        for mode in ("both", "rate", "offset"):
            bank["shared/" + mode], parameters = fit_map(
                q[fit], target[fit], q[held], mode
            )
            if mode == "both":
                pars.append(parameters)
        models = {
            "compact_ridge": (ridge(32), compact),
            "full_ridge": (ridge(32), full),
            "control_ridge": (ridge(8), np.c_[q, med[:, 0]]),
            "control_spline": (
                make_pipeline(SplineTransformer(n_knots=5, degree=3), ridge(8)),
                q[:, None],
            ),
            "forest": (
                ExtraTreesRegressor(
                    n_estimators=96,
                    min_samples_leaf=6,
                    max_features=0.8,
                    n_jobs=1,
                    random_state=45,
                ),
                full,
            ),
            "boost": (
                HistGradientBoostingRegressor(
                    loss="absolute_error",
                    max_iter=100,
                    max_leaf_nodes=12,
                    min_samples_leaf=14,
                    l2_regularization=1,
                    random_state=45,
                ),
                full,
            ),
        }
        for name, (model, x) in models.items():
            bank[name] = model.fit(x[fit], target[fit]).predict(x[held])
        for name, v in bank.items():
            predictions.setdefault(name, np.zeros(len(target)))[held] = np.clip(
                v, -1, 1
            )
    return {
        "genes": len(ids),
        "parameters_by_fold_log_scale_and_rate": pars,
        "mae": {k: float(abs(v - target).mean()) for k, v in predictions.items()},
    }


def run(root):
    original = root.parent / ORIGINAL
    out = {}
    for site, other in SITES.items():
        with (
            np.load(original / (site + "_local.npz")) as a,
            np.load(original / (other + "_local.npz")) as b,
        ):
            ids, role, i, j = pair_rows(a, b)
            late = np.stack([a["late_cal"][i], b["late_cal"][j]], axis=1)
            early = np.stack([a["early"][i], b["early"][j]], axis=1)
            if np.isfinite(late[~role]).any():
                raise ValueError("Held 24-hour measurement in diagnostic")
            use = role & np.isfinite(late).any(2).all(1)
            out[site] = screen(early[use], late[use], ids[use])
            print(site, out[site]["mae"], flush=True)
    save_json(root / "checks/shared_rate_calibration.json", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    run(args.root)

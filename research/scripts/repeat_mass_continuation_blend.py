"""Fit the registered partially pooled Brier ensembles on historical out-of-date predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_mass_continuation_models import weights
from scipy.optimize import minimize


def simplex(predictions, labels, sample_weight):
    p = np.asarray(predictions, float)
    w = np.asarray(sample_weight, float)
    w = w / w.sum()
    initial = np.full(p.shape[1], 1 / p.shape[1])
    # Subtract a common prediction column before forming the normal equations. All
    # feasible weights sum to one, so this preserves the original squared-error loss.
    centered = p - p[:, [0]]
    residual = np.asarray(labels) - p[:, 0]
    gram = centered.T @ (w[:, None] * centered) + 1e-6 * np.eye(p.shape[1])
    rhs = centered.T @ (w * residual) + 1e-6 * initial
    opt = minimize(
        lambda v: v @ gram @ v - 2 * rhs @ v,
        initial,
        jac=lambda v: 2 * (gram @ v - rhs),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(initial),
        constraints=[
            {
                "type": "eq",
                "fun": lambda v: v.sum() - 1,
                "jac": lambda v: np.ones(len(v)),
            }
        ],
        options={"ftol": 1e-13, "maxiter": 900},
    )
    if not opt.success or np.min(opt.x) < -1e-9 or abs(opt.x.sum() - 1) > 1e-7:
        raise ValueError(f"Constrained Brier fit failed: {opt.message}")
    fitted = np.maximum(0, opt.x)
    return fitted / fitted.sum()


def levels(p, y, w, sites):
    pooled = simplex(p, y, w)
    equal = np.ones(p.shape[1]) / p.shape[1]
    basis = np.eye(p.shape[1])
    pooled_best = basis[np.argmin(np.average((p - y[:, None]) ** 2, weights=w, axis=0))]
    result = {}
    for site in sorted(set(sites)):
        take = sites == site
        local = simplex(p[take], y[take], w[take])
        errors = np.average((p[take] - y[take, None]) ** 2, axis=0, weights=w[take])
        result[site] = {
            "pooled": pooled,
            "half_local": (pooled + local) / 2,
            "local": local,
            "equal": equal,
            "pooled_best": pooled_best,
            "local_best": basis[np.argmin(errors)],
        }
    return result


def libraries(names, nominee):
    prefix = "all_landmarks/"
    tree = prefix + "extra_trees/full/12"
    boosted = prefix + "hist_two_part/reduced/40"
    logit = prefix + "logistic/full/0.1"
    direct = [
        n
        for n in names
        if not any(
            k in n
            for k in (
                "/physical/",
                "/ablation/",
                "/hist_two_part/",
                "/estimated_field_only",
            )
        )
    ]
    return {
        "physical_plus_empirical": [tree, boosted, nominee],
        "replace_clock_with_direct_logistic": [tree, boosted, logit],
        "direct_empirical_trio": [tree, prefix + "hist/reduced/40", logit],
        "drop_physical_component": [tree, boosted],
        "all_empirical": direct,
        "all_classical": names,
    }


def train(original, dest):
    early = pd.read_csv(original / "source/early.csv")
    history = pd.read_csv(original / "source/calibration.csv")
    old = json.loads((original / "selection.json").read_text())["nominee"]
    with (
        np.load(dest / "oof.npz") as folds,
        np.load(original / "parts/classical.npz") as held,
    ):
        if (
            folds["names"].tolist() != held["names"].tolist()
            or folds["targets"].tolist() != held["targets"].tolist()
        ):
            raise ValueError("Historical and issued method fields differ")
        if early.id.tolist() != held["ids"].tolist() or not history.id.is_unique:
            raise ValueError("Receiving or historical identifiers differ")
        issued = held["probs"].copy().transpose(1, 0, 2)
        p = folds["probs"].copy()
        names = held["names"].tolist()
        endpoints = held["targets"].tolist()
        history = (
            history.set_index("id", drop=False).loc[folds["ids"]].reset_index(drop=True)
        )
    if len(history) != 936 or set(history.landmark) != {8} or len(early) != 2476:
        raise ValueError("Wrong eight-hour risk sets")
    outcome_banks, metadata = [], {}
    for j, target in enumerate(endpoints):
        forecasts = {}
        meta = {}
        y = history[target].to_numpy()
        w = weights(history)
        for label, chosen in libraries(names, old).items():
            ix = [names.index(n) for n in chosen]
            coefs = levels(p[:, ix, j], y, w, history.site.to_numpy())
            modes = list(next(iter(coefs.values())))
            for mode in modes:
                method = label + "/" + mode
                forecast = np.empty(len(early))
                for site, values in coefs.items():
                    mask = early.site.to_numpy() == site
                    forecast[mask] = issued[mask, :, j][:, ix] @ values[mode]
                forecasts[method] = forecast
                meta[method] = {
                    s: {k: float(v) for k, v in zip(chosen, a[mode])}
                    for s, a in coefs.items()
                }
            if label == "physical_plus_empirical":
                # Change only the physical factor while retaining these issuance weights.
                for term in ("motion", "field"):
                    swapped = [
                        *ix[:2],
                        names.index("all_landmarks/ablation/without_" + term),
                    ]
                    forecast = np.empty(len(early))
                    for site, values in coefs.items():
                        mask = early.site.to_numpy() == site
                        forecast[mask] = (
                            issued[mask, :, j][:, swapped] @ values["half_local"]
                        )
                    forecasts["replace_physical_" + term + "/fixed_half_local"] = (
                        forecast
                    )
        methods = list(forecasts)
        outcome_banks.append(np.stack([forecasts[n] for n in methods]))
        metadata[target] = meta
    probabilities = np.stack(outcome_banks, axis=2)
    if (
        not np.isfinite(probabilities).all()
        or np.max(probabilities) > 1 + 1e-12
        or np.min(probabilities) < -1e-12
    ):
        raise ValueError("Invalid receiving probability")
    np.savez_compressed(
        dest / "forecasts.npz",
        ids=early.id.to_numpy(str),
        names=methods,
        targets=endpoints,
        probs=np.clip(probabilities, 0.0, 1.0),
    )
    (dest / "weights.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("dest", type=Path)
    train(**vars(cli.parse_args()))

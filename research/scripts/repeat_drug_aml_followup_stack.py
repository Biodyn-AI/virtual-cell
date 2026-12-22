"""Fit frozen patient-balanced convex combinations on two older calibration laboratories."""

import argparse
from pathlib import Path

import numpy as np
from repeat_drug_data import digest, write_json
from scipy import sparse
from scipy.optimize import linprog

BASIS = ("tabicl_direct_median", "kumo_large_median", "tabdpt_median", "copula_3")


def fit_weights(predictions, actual, sites, patients):
    n = len(actual)
    reference = np.array([1 / 3, 1 / 3, 1 / 3, 0.0])
    matrix = np.asarray(predictions).T
    if (
        matrix.shape != (n, 4)
        or not np.isfinite(matrix).all()
        or not np.isfinite(actual).all()
    ):
        raise ValueError("Expected four finite source predictions with one target each")
    groups = np.unique(sites)
    weights = np.zeros((len(groups), n))
    for i, site in enumerate(groups):
        mask = sites == site
        donors, idx, cnt = np.unique(
            patients[mask], return_inverse=True, return_counts=True
        )
        weights[i, mask] = 1 / (len(donors) * cnt[idx])
    base = weights @ np.abs(matrix @ reference - actual)
    if np.any(base <= 0):
        raise ValueError("Reference source error must be positive")
    # Variables are the four mixing weights, one absolute residual per row, and
    # the maximum relative laboratory loss. The sparse identity avoids a dense n² array.
    diag = sparse.eye(n)
    zero = sparse.csr_matrix((n, 1))
    unit = np.array([[1.0, 1.0, 1.0, 1.0]])
    absolute = sparse.vstack(
        [sparse.hstack([matrix, -diag, zero]), sparse.hstack([-matrix, -diag, zero])]
    ).tocsr()
    domains = sparse.hstack(
        [
            sparse.csr_matrix((len(groups), 4)),
            weights / base[:, None],
            -np.ones((len(groups), 1)),
        ]
    ).tocsr()

    def optimize(enable_copula, minimax):
        bounds = (
            [(0, None)] * 3
            + [(0, None) if enable_copula else (0, 0)]
            + [(0, None)] * (n + 1)
        )
        objective = np.r_[
            np.zeros(4),
            np.zeros(n) if minimax else weights.mean(0),
            1.0 if minimax else 0.0,
        ]
        inequality = sparse.vstack([absolute, domains]) if minimax else absolute
        upper = (
            np.r_[actual, -actual, np.zeros(len(groups))]
            if minimax
            else np.r_[actual, -actual]
        )
        fit = linprog(
            objective,
            A_ub=inequality,
            b_ub=upper,
            A_eq=sparse.hstack([unit, sparse.csr_matrix((1, n + 1))]),
            b_eq=[1.0],
            bounds=bounds,
            method="highs",
        )
        if not fit.success:
            raise ValueError("Source convex fit failed: " + fit.message)
        return fit.x[:4]

    full = optimize(True, True)
    no_curve = optimize(False, True)
    return {
        k: v.tolist()
        for k, v in {
            "historic_minimax_half": 0.5 * full + 0.5 * reference,
            "minimax": full,
            "without_copula": 0.5 * no_curve + 0.5 * reference,
            "minimax_no_curve_unshrunk": no_curve,
            "pooled_mae": optimize(True, False),
            "public_average": reference,
        }.items()
    }


def apply_weights(predictions, weights):
    predictions = np.asarray(predictions)
    return {name: np.asarray(weight) @ predictions for name, weight in weights.items()}


def calibrate(folder):
    bundles = [
        folder / "development" / f"public_{panel}_basis.npz"
        for panel in ("shared", "check")
    ]
    tables = []
    for p in bundles:
        with np.load(p) as z:
            tables.append(dict(z))
    if set(tables[0]["drug"]) & set(tables[1]["drug"]):
        raise ValueError("Older source drug panels must be disjoint")
    preds = np.concatenate([a["basis"] for a in tables], axis=1)
    actual, site, family = [
        np.concatenate([a[k] for a in tables]) for k in ("actual", "site", "family")
    ]
    weights = fit_weights(preds, actual, site, family)
    write_json(
        folder / "source_ensemble_weights.json",
        {
            "basis": list(BASIS),
            "weights": weights,
            "source_curves": len(actual),
            "source_people": len(set(family)),
            "panels": {p.name: digest(p) for p in bundles},
            "plan_sha256": digest(folder / "frozen_plan.md"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    calibrate(p.parse_args().folder)

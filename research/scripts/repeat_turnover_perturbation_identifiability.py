"""Estimate reproducibility of treatment contrasts in disjoint, previously allocated calibration cultures."""

import argparse
import itertools
import warnings
from pathlib import Path

import numpy as np
from repeat_turnover_perturbation import (
    NOMINEE,
    ORIGINAL,
    SITES,
    kinetic_bank,
    lad,
    pair_rows,
    ridge,
    stable_projection,
)
from repeat_turnover_recovery_weights import gene_folds
from repeat_turnover_sparse_source import save_json
from scipy.stats import spearmanr


def disjoint_covariances(control, perturbed):
    pairs = list(itertools.product(range(control.shape[1]), range(perturbed.shape[1])))
    result = []
    for (a, b), (c, d) in itertools.combinations(pairs, 2):
        if a == c or b == d:
            continue
        one = perturbed[:, b] - control[:, a]
        two = perturbed[:, d] - control[:, c]
        ok = np.isfinite(one) & np.isfinite(two)
        if ok.sum() < 10 or min(np.ptp(one[ok]), np.ptp(two[ok])) == 0:
            continue
        result.append(
            {
                "indices": [a, b, c, d],
                "genes": int(ok.sum()),
                "covariance": float(np.cov(one[ok], two[ok])[0, 1]),
                "spearman": float(spearmanr(one[ok], two[ok]).statistic),
            }
        )
    return result


def estimate(early, late, ids):
    med = np.nanmedian(early, axis=2)
    target = np.nanmedian(late, axis=2)
    dy = target[:, 1] - target[:, 0]
    dx = med[:, 1] - med[:, 0]
    folds = gene_folds(ids, "paired-retention-F45", 4)
    output = {}
    settings = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sample_var = np.nanvar(early, 2, ddof=1)
    count = np.isfinite(early).sum(2)
    for f in range(4):
        fit = folds != f
        held = ~fit
        masked = np.where(fit[:, None], target, np.nan)
        bank, pars = kinetic_bank(early, masked, fit)
        stable = pars["stable_multiplier"] * med.min(1)
        # Keep each protein's stable pool fixed across donor draws in the diagnostic.
        projected = stable_projection(early, stable[:, None, None])
        comparisons = disjoint_covariances(projected[fit, 0, :], projected[fit, 1, :])
        empirical = max(0.0, float(np.median([v["covariance"] for v in comparisons])))
        d = bank["kinetic/stable"]
        middle = np.median(d[fit])
        remaining = np.divide(
            med - stable[:, None],
            (1 - stable)[:, None],
            out=np.zeros_like(med),
            where=stable[:, None] < 1,
        )
        variance = (
            np.where(np.isfinite(sample_var), sample_var, pars["pooled_arm_variances"])
            * np.pi
            / (2 * count)
        )
        noise = ((4 * remaining**3) ** 2 * variance).sum(1)
        weight = np.divide(
            empirical,
            empirical + noise,
            out=np.zeros(len(ids)),
            where=empirical + noise > 0,
        )
        x = middle + weight * (d - middle)
        prediction = lad(x[fit], dy[fit], x[held])
        design = np.c_[med, dx, count, variance]
        comparison = {
            "empirical_repeat_covariance": prediction,
            "registered": bank[NOMINEE][held],
            "unshrunken": bank["kinetic/stable_lad"][held],
            "median": np.full(held.sum(), np.median(dy[fit])),
            "ridge": ridge(32).fit(design[fit], dy[fit]).predict(design[held]),
        }
        for k, v in comparison.items():
            output.setdefault(k, np.zeros(len(dy)))[held] = np.clip(v, -1, 1)
        settings.append(
            {
                "n": int(fit.sum()),
                "empirical_covariance": empirical,
                "original_signal": pars["signal_variance"],
                "median_held_weight": float(np.median(weight[held])),
            }
        )
    return {
        "genes": len(ids),
        "early_to_late_signed_effect_spearman": float(spearmanr(dx, dy).statistic),
        "early_repeats": disjoint_covariances(early[:, 0], early[:, 1]),
        "late_repeats": disjoint_covariances(late[:, 0], late[:, 1]),
        "oof_mae": {k: float(abs(v - dy).mean()) for k, v in output.items()},
        "folds": settings,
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
            out[site] = estimate(early[use], late[use], ids[use])
            print(
                site,
                out[site]["early_to_late_signed_effect_spearman"],
                out[site]["oof_mae"],
                flush=True,
            )
    save_json(root / "checks/calibration_contrast_reliability.json", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    run(args.root)

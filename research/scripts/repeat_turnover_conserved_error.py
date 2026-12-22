"""Test whether earlier laboratories' signed per-protein errors transport to receiving calibrators."""

import argparse
import hashlib
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from repeat_dry_mass_score import immutable
from repeat_turnover_multichemistry import ARCHIVE
from repeat_turnover_reliability import LAB, read
from repeat_turnover_sparse_source import save_npz
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge


def signed_error(forecast, outcomes):
    ids = forecast["ids"].tolist()
    if set(ids) & set(forecast["anchors"]) or len(set(ids)) != len(ids):
        raise ValueError("A predicted protein appeared inside its own fit")
    k = forecast["names"].tolist().index("tabicl/residual/median")
    return {
        g: outcomes[g] - v
        for g, v in zip(ids, forecast["values"][:, k], strict=True)
        if g in outcomes and np.isfinite(outcomes[g])
    }


def previous_errors(analyses):
    timed = analyses / "2026-12-07-repeat-turnover-6to7h"
    labs = defaultdict(list)
    for s, (directory, hour) in ARCHIVE.items():
        p = read(analyses, s, directory, hour)
        outcomes = dict(zip(p["gene"], p["late"], strict=True))
        errors = {}
        for fold in ("0", "1", "2", "3", "full"):
            with np.load(timed / "parts" / (s + "_tabicl_" + fold + ".npz")) as bank:
                rows = signed_error(bank, outcomes)
            if set(errors) & set(rows):
                raise ValueError("A historical protein was scored twice")
            errors.update(rows)
        v = np.asarray(list(errors.values()))
        median = np.median(v)
        mad = np.median(abs(v - median))
        if not mad > 0:
            raise ValueError("Historical error scale is not positive")
        labs[LAB.get(s, s)].append(
            {g: (e - median) / mad for g, e in errors.items() if not g.startswith("@")}
        )
    return labs


def folded_errors(ids, base, outcome, sources):
    folds = np.array(
        [
            int.from_bytes(
                hashlib.sha256(("prior protein errors/" + g).encode()).digest()[:4],
                "big",
            )
            % 4
            for g in ids
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        score = np.nan_to_num(np.nanmedian(sources, axis=1))
    design = np.c_[base, score, np.nan_to_num(sources), np.isfinite(sources)]
    predictions = {
        n: np.full(len(ids), np.nan)
        for n in (
            "unchanged",
            "median_bias",
            "huber_conserved",
            "source_ridge",
            "absolute_boost",
        )
    }
    for fold in range(4):
        fit = folds != fold
        test = ~fit
        residual = outcome[fit] - base[fit]
        corrections = {
            "unchanged": 0,
            "median_bias": np.median(residual),
            "huber_conserved": HuberRegressor(alpha=0.1, max_iter=400)
            .fit(score[fit, None], residual)
            .predict(score[test, None]),
            "source_ridge": Ridge(alpha=15.0)
            .fit(design[fit], residual)
            .predict(design[test]),
            "absolute_boost": HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=80,
                max_leaf_nodes=8,
                l2_regularization=1,
                random_state=437,
            )
            .fit(design[fit], residual)
            .predict(design[test]),
        }
        for n, b in corrections.items():
            predictions[n][test] = np.clip(base[test] + b, 0, 1)
    return predictions


def within_original_folds(ids, base, outcome, sources):
    from repeat_turnover_multichemistry_fit import calibration_folds

    groups = calibration_folds(ids)
    out = {}
    for fold in np.unique(groups):
        block = groups == fold
        # All input base forecasts inside this block share a fit that never used
        # any of its labels, including the second-stage evaluation labels.
        for k, v in folded_errors(
            ids[block], base[block], outcome[block], sources[block]
        ).items():
            out.setdefault(k, np.full(len(ids), np.nan))[block] = v
    return out


def nested_sensitivity(output):
    report = {}
    for site in ("colorado", "padova", "colorado_diff"):
        with np.load(output / (site + ".npz")) as z:
            names = z["names"].tolist()
            y = z["calibrator_y"]
            base = z["values"][:, names.index("unchanged")]
            estimates = within_original_folds(z["ids"], base, y, z["historical_error"])
        report[site] = {n: float(np.mean(abs(v - y))) for n, v in estimates.items()}
    immutable(output / "within_original_source_folds.json", report)


def run(analyses, output):
    output.mkdir(exist_ok=True, parents=True)
    labs = previous_errors(analyses)
    receiving = analyses / "2026-12-07-repeat-turnover-multichemistry"
    report = {}
    for s in ("colorado", "padova", "colorado_diff"):
        # This screen uses no receiving query targets. Keep the two 24h sources
        # structurally distinct in the reader to make disclosure detectable.
        with (
            np.load(receiving / "models" / (s + "_kumo_large.npz")) as k,
            np.load(receiving / (s + "_local.npz")) as loc,
        ):
            ids = k["train_ids"]
            base = k["oof"]
            if np.isfinite(loc["late_cal"][~loc["anchor"]]).any() or not set(
                ids
            ) <= set(loc["ids"][loc["anchor"]]):
                raise ValueError("Unpermitted receiving reference")
            lookup = {g: i for i, g in enumerate(loc["ids"])}
            y = np.nanmedian(loc["late_cal"][[lookup[g] for g in ids]], axis=1)
        if not np.isfinite(y).all():
            raise ValueError("Missing out-of-fold calibration outcome")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sources = np.column_stack(
                [
                    np.nanmedian(
                        [[row.get(g, np.nan) for g in ids] for row in labs[lab]], axis=0
                    )
                    for lab in sorted(labs)
                ]
            )
            median = np.nanmedian(sources, axis=1)
        observed = np.isfinite(median)
        rho = float(spearmanr(median[observed], (y - base)[observed]).statistic)
        preds = folded_errors(ids, base, y, sources)
        names = sorted(preds)
        values = np.column_stack([preds[n] for n in names])
        err = dict(zip(names, abs(values - y[:, None]).mean(0).tolist(), strict=True))
        info = {
            "calibrators": len(ids),
            "with_previous_error": int(observed.sum()),
            "historical_labs": sorted(labs),
            "signed_spearman": rho,
            "mae": err,
            "screen_pass": bool(
                rho > 0 and err["huber_conserved"] < err["median_bias"]
            ),
        }
        report[s] = info
        save_npz(
            output / (s + ".npz"),
            dict(
                ids=ids,
                names=np.array(names),
                values=values,
                calibrator_y=y,
                historical_error=sources,
            ),
        )
        print(s, info, flush=True)
    immutable(output / "calibration_screen.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("analyses", type=Path)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    run(a.analyses, a.output)
    nested_sensitivity(a.output)

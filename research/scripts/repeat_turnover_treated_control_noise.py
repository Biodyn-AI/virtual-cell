"""Measure the effect of using the same physical control on both axes in development data."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_turnover_treated_control import STUDIES
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def triple_diagnostic(controls, treated, c_names, t_names):
    if (
        len(set(c_names)) != len(c_names)
        or len(set(t_names)) != len(t_names)
        or set(c_names) != set(t_names)
    ):
        raise ValueError("Ambiguous physical cultures")
    triples = []
    for i, first in enumerate(c_names):
        for j, second in enumerate(c_names):
            if i == j:
                continue
            for k, drug in enumerate(t_names):
                if drug in (first, second):
                    continue
                a, b, t = controls[:, i], controls[:, j], treated[:, k]
                ok = np.isfinite(a + b + t)
                if ok.sum() < 8:
                    continue
                a, b, t = a[ok], b[ok], t[ok]
                same = spearmanr(a, t - a).statistic
                independent = spearmanr(a, t - b).statistic
                if not np.isfinite([same, independent]).all():
                    continue
                triples.append(
                    {
                        "predictor_control": first,
                        "independent_control": second,
                        "treated_culture": drug,
                        "genes": int(ok.sum()),
                        "same_control_rho": float(same),
                        "independent_control_rho": float(independent),
                        "within_control_abs_diff": float(np.mean(abs(a - b))),
                        "treated_control_abs_diff": float(np.mean(abs(t - b))),
                    }
                )
    return {
        "triples": triples,
        **{
            key: float(np.median([r[key] for r in triples])) if triples else None
            for key in (
                "same_control_rho",
                "independent_control_rho",
                "within_control_abs_diff",
                "treated_control_abs_diff",
            )
        },
    }


def partial_ridge(source, folds):
    ctrl, drug, u, y = (
        np.nanmedian(source["control6"], axis=1),
        np.nanmedian(source["treated6"], axis=1),
        source["control24"],
        source["treated24"],
    )
    groups = {
        "late_control_alone": u[:, None],
        "two_early_arms": np.column_stack([ctrl, drug]),
        "late_control_and_two_early_arms": np.column_stack([u, ctrl, drug]),
    }
    out = {}
    for key, design in groups.items():
        pred = np.full_like(y, np.nan)
        coeff = []
        for fold in sorted(set(folds)):
            tr = folds != fold
            scale = StandardScaler().fit(design[tr])
            model = Ridge(alpha=1.0).fit(scale.transform(design[tr]), y[tr])
            pred[~tr] = np.clip(model.predict(scale.transform(design[~tr])), 0, 1)
            coeff.append((model.coef_ / scale.scale_).tolist())
        out[key] = {
            "mae": float(np.mean(abs(pred - y))),
            "raw_fraction_coefficients": coeff,
        }
    return out


def audit(folder):
    summary = {}
    raw = folder.parents[1]
    for site, (study, ctrl, trt) in STUDIES.items():
        with (
            np.load(folder / f"{site}_calibration.npz") as z,
            np.load(folder / f"{site}_oof.npz") as prediction,
        ):
            genes = z["ids"].tolist()
            assert np.array_equal(prediction["ids"], genes)
            sources = []
            units = []
            for name in (ctrl, trt):
                with np.load(raw / study / f"{name}_local.npz") as loc:
                    if np.isfinite(loc["late_cal"][~loc["anchor"]]).any():
                        raise ValueError(
                            "Held values exposed to developmental diagnostic"
                        )
                    by_gene = {
                        g: row
                        for g, row in zip(
                            loc["ids"][loc["anchor"]],
                            loc["late_cal"][loc["anchor"]],
                            strict=True,
                        )
                    }
                    sources.append(np.array([by_gene[g] for g in genes]))
                    units.append(loc["physical"].tolist())
            if not np.array_equal(
                z["treated24"], np.nanmedian(sources[1], 1)
            ) or not np.array_equal(z["control24"], np.nanmedian(sources[0], 1)):
                raise ValueError(
                    "Physical medians do not reproduce the original target"
                )
            summary[site] = {
                "genes": len(genes),
                "control_measurement": triple_diagnostic(*sources, *units),
                "fixed_ridge_features": partial_ridge(z, prediction["fold"]),
            }
    (folder / "control_measurement.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    audit(cli.parse_args().folder)

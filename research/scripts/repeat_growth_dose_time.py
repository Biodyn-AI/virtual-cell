"""Test whether the 24-to-48-hour change in a dose-response curve anticipates later growth."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_matrix_analog_score import save_immutable
from repeat_sparse_growth import features, mechanism
from repeat_sparse_growth_archive import institution
from repeat_sparse_growth_seal import KEYS, weighted_mae
from sklearn.isotonic import isotonic_regression


def suppress(doses, effect, query):
    """Interpolate cumulative deficit against the vehicle in log concentration, holding endpoints flat."""
    return np.interp(np.log(query), np.log(doses), effect)


def fit_early(dose, early, later):
    """Find vertical scaling and a horizontal shift that reproduce the second early curve."""
    candidates = []
    for power in (0.0, 0.5, 1.0, 1.5, 2.0):
        for shift in (-1.0, 0.0, 1.0):
            pred = 2**power * suppress(dose, early, dose * 2**shift)
            # If early effects are uninformative prefer constant inhibition of the growth rate.
            penalty = 0.015 * ((power - 1) ** 2 + shift**2)
            candidates.append(
                (
                    np.mean(np.abs(pred - later)) + penalty,
                    abs(power - 1) + abs(shift),
                    power,
                    shift,
                )
            )
    return min(candidates)[2:]


def extrapolate(dose, effect48, vehicle_next, power, shift):
    deficit72 = 1.5**power * suppress(dose, effect48, dose * 1.5**shift)
    return vehicle_next + effect48 - deficit72


def estimate(frame):
    f = frame.reset_index(drop=True)
    z = features(f)
    # Previous growth extrapolation is common to all variants when a panel has no zero-dose control.
    predicted = {
        name: z["g"].copy()
        for name in (
            "previous_rate",
            "flat",
            "native_density",
            "effect_constant",
            "effect_linear",
            "effect_accelerating",
            "shift_only",
            "vertical_only",
            "fitted",
            "isotonic_fitted",
            "mean_previous_fitted",
            "density_fitted",
            "density_mean_previous_fitted",
        )
    }
    predicted["flat"][:] = 0
    predicted["native_density"] = mechanism(z, 2.0, 0.0)
    coverage = np.zeros(len(f), bool)
    settings = []
    for group_id, part in f.groupby(["site", "plate", "line"]):
        control = part[part.dose.eq(0)].index.to_numpy()
        if not len(control):
            continue
        a, b = np.median(z["a"][control]), np.median(z["b"][control])
        v = np.log2(b / a)
        vehicle_density = np.median(predicted["native_density"][control])
        for drug, series in part[part.dose.gt(0)].groupby("drug"):
            series = series.sort_values("dose")
            j = series.index.to_numpy()
            dose = series.dose.to_numpy()
            if len(dose) < 2:
                continue
            if (np.diff(dose) <= 0).any():
                raise ValueError("Repeated dose in same physical curve")
            effect24 = np.log2(a / z["a"][j])
            effect48 = np.log2(b / z["b"][j])
            rho, shift = fit_early(dose, effect24, effect48)
            mon24 = isotonic_regression(effect24, increasing=True)
            mon48 = isotonic_regression(effect48, increasing=True)
            mrho, mshift = fit_early(dose, mon24, mon48)
            coverage[j] = True
            for key, exponent, displacement in [
                ("effect_constant", 0.0, 0.0),
                ("effect_linear", 1.0, 0.0),
                ("effect_accelerating", 2.0, 0.0),
                ("shift_only", 1.0, shift),
                ("vertical_only", rho, 0.0),
                ("fitted", rho, shift),
            ]:
                predicted[key][j] = extrapolate(
                    dose, effect48, v, exponent, displacement
                )
            predicted["isotonic_fitted"][j] = extrapolate(dose, mon48, v, mrho, mshift)
            predicted["mean_previous_fitted"][j] = 0.5 * (
                predicted["previous_rate"][j] + predicted["fitted"][j]
            )
            predicted["density_fitted"][j] = extrapolate(
                dose, effect48, vehicle_density, rho, shift
            )
            predicted["density_mean_previous_fitted"][j] = 0.5 * (
                predicted["previous_rate"][j] + predicted["density_fitted"][j]
            )
            settings.append(
                {
                    "site": group_id[0],
                    "plate": str(group_id[1]),
                    "line": group_id[2],
                    "drug": drug,
                    "rho": rho,
                    "shift": shift,
                    "n": len(j),
                }
            )
    return predicted, coverage, settings


def score_groups(methods, frame, mask):
    units = frame.plate.astype(str) + "/" + frame.line
    observed = np.log2((frame.count72.to_numpy() + 1) / (frame.count48.to_numpy() + 1))
    v = np.stack(list(methods.values()), axis=1)
    scores = weighted_mae(
        abs(v[mask] - observed[mask, None]),
        units[mask].to_numpy(),
        frame.drug[mask].to_numpy(),
    )
    return dict(zip(methods, scores.tolist()))


def study(root, source, out):
    old = pd.read_csv(root / "development.csv.gz")
    early = pd.read_csv(root / "receiving.csv.gz")
    if "count72" in early and early.count72.notna().any():
        raise ValueError("The prediction entry point requires a masked receiving table")
    old_pred, old_coverage, old_specs = estimate(old.drop(columns="count72"))
    by_site = {}
    for site in old.site.unique():
        valid = (old.site == site) & old.dose.gt(0) & old.count72.notna()
        by_site[site] = score_groups(old_pred, old, valid)
    # Select one transferable rule by its worst historical institution relative to previous growth.
    keys = list(old_pred)
    ratios = {k: {} for k in keys}
    lab = institution(old.site)
    for inst in np.unique(lab):
        origins = old.loc[lab == inst, "site"].unique()
        for k in keys:
            ratios[k][str(inst)] = float(
                np.mean([by_site[s][k] / by_site[s]["previous_rate"] for s in origins])
            )
    candidate = min(keys, key=lambda k: (max(ratios[k].values()), k))
    pred, covered, spec = estimate(early.drop(columns="count72", errors="ignore"))
    out.mkdir(exist_ok=True, parents=True)
    tab = early[list(KEYS)].copy()
    for key, values in pred.items():
        tab[key] = values
    tab.to_csv(out / "early_only_forecasts.csv.gz", index=False)
    late = pd.read_csv(
        source / "late_nuclear_counts.csv",
        float_precision="round_trip",
        dtype={k: str for k in KEYS[:-1]},
    )
    outcome = late.groupby(list(KEYS), as_index=False).count72.mean()
    full = early.drop(columns="count72", errors="ignore").merge(
        outcome, on=list(KEYS), how="left", validate="one_to_one"
    )
    full["covered"] = covered
    external = {}
    for site in full.site.unique():
        take = full.site.eq(site) & full.dose.gt(0) & full.count72.notna()
        external[site] = {
            "scores": score_groups(pred, full, take),
            "groups": int(take.sum()),
            "fit_coverage": int(covered[take].sum()),
        }
    save_immutable(
        out / "development.json",
        {
            "selected_from_history": candidate,
            "institution_ratios": ratios,
            "historical_errors": by_site,
            "historical_groups_with_controls_and_dose_series": int(old_coverage.sum()),
            "external": external,
            "external_curve_parameters": spec,
            "historical_curve_parameters": old_specs,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("physical", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    study(a.study, a.physical, a.output)

"""Reproduce the two-direction historical cross-assay evaluation by matched donor."""
import argparse
import json
from pathlib import Path

import numpy as np


def paired_site_losses(donors, sites, labels, probabilities):
    """Align the same physical donors across both assays before resampling."""
    donors, sites = np.asarray(donors), np.asarray(sites)
    if labels.shape != (len(donors), 3) or probabilities.shape[:2] != labels.shape:
        raise ValueError("Expected one probability and historical label per drug pair")
    if set(sites) != {"Broad", "Sanger"} or not np.isfinite(probabilities).all():
        raise ValueError("Historical probabilities or assay identifiers are incomplete")
    patient_names = sorted(set(donors))
    losses = {}
    for site in ("Broad", "Sanger"):
        rows = np.flatnonzero(sites == site)
        locations = {donors[i]: i for i in rows}
        if len(locations) != len(rows) or set(locations) != set(patient_names):
            raise ValueError("Expected the same distinct donors in each direction")
        ordered = [locations[d] for d in patient_names]
        losses[site] = ((probabilities[ordered] - labels[ordered, :, None]) ** 2).mean(axis=1)
    return patient_names, losses


def analyze(crossfit, physical):
    models = crossfit["models"]
    matched = physical["matched_indices"]
    forecasts = np.asarray(crossfit["historical_crossfit"]).reshape(len(matched), 3, len(models))
    donors, losses = paired_site_losses(physical["donors"][matched], physical["sites"][matched],
                                        physical["truth"][matched], forecasts)
    total = len(donors)
    nominee = models.index("paired_pathway")
    rivals = [i for i in range(len(models)) if i != nominee]
    weights = np.random.default_rng(11241).multinomial(total, np.full(total, 1 / total), 16384) / total
    contrasts = {}
    for name in ("expression_only", "assay_no_pathway", "strongest_historical_control"):
        estimates, intervals, draws = {}, {}, []
        for site, site_losses in losses.items():
            observed = site_losses.mean(axis=0)
            for model, error in zip(models, observed, strict=True):
                if abs(error - crossfit["reports"][site]["per_method_brier"][model]) > 1e-12:
                    raise ValueError("Historical probabilities do not reproduce the archived Brier errors")
            delta = site_losses - site_losses[:, [nominee]]
            subset = rivals if name == "strongest_historical_control" else [models.index(name)]
            paired = (weights @ delta[:, subset]).min(axis=1)
            estimates[site] = float(delta[:, subset].mean(axis=0).min())
            intervals[site] = np.quantile(paired, [.025, .975]).tolist()
            draws.append(paired)
        joint = np.minimum(*draws)
        contrasts[name] = dict(gain=estimates, percentile_95=intervals,
                               minimum_gain=min(estimates.values()),
                               joint_minimum_percentile_95=np.quantile(joint, [.025, .975]).tolist())
    return dict(paired_donors=total, historical_only=True, resamples=16384, seed=11241,
                models=models, brier={s: dict(zip(models, a.mean(axis=0).tolist())) for s, a in losses.items()},
                comparisons=contrasts, same_donors_resampled_in_each_direction=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    crossfit = json.loads((args.historical / "five_fold.json").read_text())
    with np.load(args.historical / "historical_inputs.npz") as packet:
        report = analyze(crossfit, packet)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

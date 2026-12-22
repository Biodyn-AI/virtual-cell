"""Score proliferation priors at matched endpoint doses in Albeck, Gross and Worster."""
import argparse
import json
from pathlib import Path

import numpy as np

from score_finite_bath_growth import anchor, donor_curve, interp_doses


def evaluate(doses_ng, observed, scale):
    doses = np.asarray(doses_ng, dtype=float)
    observed = np.asarray(observed, dtype=float)
    if (len(doses) < 3 or doses.shape != observed.shape or doses[0] != 0 or np.any(np.diff(doses) <= 0)
            or not np.isfinite(doses).all() or not np.isfinite(observed).all()):
        raise ValueError("Expected finite observations on increasing doses starting from vehicle")
    endpoints = observed[[0, -1]]
    if scale not in ("raw", "log") or (scale == "log" and min(endpoints) <= 0):
        raise ValueError("Invalid response scale or logarithmic anchors")

    shapes = {name: doses / (doses + k) for name, k in (
        ("albeck_50pg", .05), ("albeck_range_midpoint", np.sqrt(.05 * .1)),
        ("albeck_100pg", .1), ("richter_1300pg", 1.3))}
    # Richter Figure 4A, top-left panel. Vertical positions of the eight black
    # marker centers from the publisher's 2007-by-958 PNG. Its caption gives the
    # actual zero-dose separately from its plotting position on the log axis.
    donor_doses = [0., 1., 2., 5., 10., 20., 50., 100.]
    marker_y = np.array([205., 158., 151., 115., 113., 100., 109., 96.])
    shapes["richter_direct"] = interp_doses(doses, donor_doses, -marker_y)
    return {name: error(shape, observed, scale) for name, shape in shapes.items()}


def error(shape, observed, scale):
    observed = np.asarray(observed, dtype=float)
    endpoints = observed[[0, -1]]
    predicted = (anchor(shape, endpoints) if scale == "raw" else
                 np.exp(anchor(shape, np.log(endpoints))))
    return {"mae": float(np.mean(abs(predicted[1:-1] - observed[1:-1]))),
            "predictions": predicted.tolist()}


def transfer(donor_doses, donor_levels, receiver_doses, observed, fit, scale="raw"):
    # All K estimation and interpolation use only the donor dose-response data.
    shape = donor_curve(donor_doses, donor_levels, receiver_doses, fit)
    return error(shape, observed, scale)


def build(directory):
    albeck = json.loads((directory / "finite_bath_growth_scores.json").read_text())
    gross = json.loads((directory / "native_growth_dose_scores.json").read_text())["measurements"]["EGF"]
    worster = json.loads((directory / "worster_prb_observations.json").read_text())
    albeck_dose, albeck_prb = np.asarray(albeck["doses_pg_ml"]) / 1000, albeck["observed_percent"]
    gross_dose, gross_count = [r["dose"] for r in gross], np.array([r["count"] for r in gross])
    worster_dose = np.asarray(worster["doses_pg_ml"]) / 1000
    worster_prb = worster["percent_pRb_positive"]["none"]
    output = {"Albeck_pRb": evaluate(albeck_dose, albeck_prb, "raw"),
              "Worster_pRb": evaluate(worster_dose, worster_prb, "raw")}
    for scale in ("raw", "log"):
        gross_panel = evaluate(gross_dose, gross_count, scale)
        for fit in (False, True):
            kind = "hill" if fit else "direct"
            # Gross is a cumulative population endpoint. Report both candidate scales for it.
            source = gross_count if scale == "raw" else np.log(gross_count)
            output["Worster_pRb"][f"gross_{scale}_{kind}"] = transfer(
                gross_dose, source, worster_dose, worster_prb, fit)
            gross_panel["albeck_" + kind] = transfer(albeck_dose, albeck_prb, gross_dose, gross_count, fit, scale)
        output["Gross_EGF_" + scale] = gross_panel
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = parser.parse_args()
    print(json.dumps(build(args.results_dir), indent=2, allow_nan=False))

"""Predict intermediate-dose responses given vehicle, high dose, and one intermediate measurement."""
import argparse
import json
from pathlib import Path

import numpy as np


def predict(doses, first_positive, middle, top, low_y, middle_y, high_y):
    x = np.asarray(doses, dtype=float)
    if (not np.isfinite(x).all() or not np.isfinite([first_positive, middle, top, low_y, middle_y, high_y]).all()
            or np.any(x < 0) or np.any(x > top) or not 0 < first_positive <= middle < top or low_y == high_y):
        raise ValueError("Supply finite ordered doses and distinct vehicle and highest-dose responses")
    q = (middle_y - low_y) / (high_y - low_y)
    half, boundary = None, None
    # After fixing the two endpoints, the achievable response at middle lies
    # between straight-line growth (EC50 -> infinity) and saturation (EC50 -> 0).
    if q <= middle / top:
        scaled = x / top
        boundary = "power_law_limit"
    elif q >= 1:
        scaled = (x > 0).astype(float)
        boundary = "saturated_limit"
    else:
        half = middle * top * (1. - q) / (q * top - middle)
        scaled = (x / (x + half)) * (1. + half / top)
    anchor_x = np.array([0., middle, top])
    anchor_y = [low_y, middle_y, high_y]
    curves = {"Hill": low_y + scaled * (high_y - low_y),
              "linear_interpolation": np.interp(x, anchor_x, anchor_y),
              "log_interpolation": np.interp(np.log1p(x / first_positive),
                                             np.log1p(anchor_x / first_positive), anchor_y)}
    curves["equal_average"] = np.mean(list(curves.values()), axis=0)
    source_half = np.sqrt(first_positive * top)
    curves["endpoints_only_Hill"] = low_y + (high_y - low_y) * x / (x + source_half) * (1. + source_half / top)
    return {"ec50": half, "boundary": boundary, "observed_fraction_at_anchor": q,
            "curves": {k: v.tolist() for k, v in curves.items()}}


def score_panel(x, y):
    x, y = np.array(x, dtype=float), np.array(y, dtype=float)
    if x[0] != 0 or x.size < 4 or not np.all(np.diff(x) > 0) or not np.isfinite(y).all():
        raise ValueError("Panel must contain vehicle and at least three ordered positive doses")
    # The concentration schedule alone sets the single intermediate calibration point.
    candidates = np.arange(1, len(x) - 1)
    anchor_index = candidates[np.argmin(abs(np.log(x[candidates]) - np.log(np.sqrt(x[1] * x[-1]))))]
    keep = candidates[candidates != anchor_index]
    forecast = predict(x[keep], x[1], x[anchor_index], x[-1], y[0], y[anchor_index], y[-1])
    errors = {k: float(np.mean(abs(y[keep] - pred))) for k, pred in forecast["curves"].items()}
    return {"calibration_doses": x[[0, anchor_index, -1]].tolist(), "calibration_values": y[[0, anchor_index, -1]].tolist(),
            "held_doses": x[keep].tolist(), "held_values": y[keep].tolist(), "mae": errors, **forecast}


def score(folder):
    def read(name):
        return json.loads((folder / name).read_text())
    report = {}
    for ligand, rows in read("native_growth_dose_scores.json")["measurements"].items():
        report["Gross_" + ligand] = score_panel([r["dose"] for r in rows], [r["count"] for r in rows])
    albeck = read("albeck_prb_observations.json")
    report["Albeck"] = score_panel(albeck["doses_pg_ml"], albeck["percent_pRb_positive"])
    worster = read("worster_prb_observations.json")
    for arm, values in worster["percent_pRb_positive"].items():
        report["Worster_" + arm] = score_panel(worster["doses_pg_ml"], values)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    example = cmds.add_parser("predict")
    example.add_argument("--doses", nargs="+", type=float, required=True)
    example.add_argument("--first-positive", type=float, required=True)
    example.add_argument("--middle", type=float, required=True)
    example.add_argument("--top", type=float, required=True)
    example.add_argument("--measured", nargs=3, type=float, required=True, metavar=("VEHICLE", "MIDDLE", "TOP"))
    benchmark = cmds.add_parser("score")
    benchmark.add_argument("folder", type=Path)
    benchmark.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "score":
        args.output.write_text(json.dumps(score(args.folder), indent=2, allow_nan=False) + "\n")
    else:
        print(json.dumps(predict(args.doses, args.first_positive, args.middle, args.top, *args.measured),
                         indent=2, allow_nan=False))

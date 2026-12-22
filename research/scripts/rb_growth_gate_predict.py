"""Forecast the change in a drug/vehicle count ratio after a 24-hour molecular measurement."""
import argparse
import json
from pathlib import Path

from lineage_clock import load
from rb_growth_gate_model import GRIDS, growth_change
from rb_independent_division import digest

RESULTS = Path(__file__).resolve().parents[1] / "results"
PALBO_HOURS = (35.5, *GRIDS)
METHODS = ("hill", "native_scaled", "occupancy_scaled", "interpolation")


def measured(model, treated, vehicle, end, palbociclib_assay=False):
    if end not in (PALBO_HOURS if palbociclib_assay else GRIDS):
        raise ValueError("Use 41 or 48 hours after treatment; the 35.5 h endpoint was tested only for palbociclib")
    change = growth_change(treated, vehicle, model["hourly_rate"], end - 24)
    return dict(origin_hour=24, end_hour=end, treated_fraction=treated, vehicle_fraction=vehicle,
                endpoint="(treated nuclei / vehicle nuclei) at endpoint divided by that ratio at 24 h",
                log2_change=change, relative_growth_fold=2**change)


def palbociclib(model, fit, dose, end, method):
    held = fit["stages"]["leave_one_dose"]
    key = str(float(dose))
    if method not in METHODS or key not in held:
        raise ValueError(f"Choose a supported molecular model and a measured dose in µM: {', '.join(sorted(held, key=float))}")
    # The six biochemical calibration wells exclude the requested dose. The
    # fixed plate supplies the vehicle fraction used for the published scores.
    source = held[key]
    vehicle = model["vehicle"]["fractions"]["pRB"][1]
    ratio = 2**source["predicted_log2"][method]
    forecast = measured(model, min(1., vehicle * ratio), vehicle, end, palbociclib_assay=True)
    return dict(**forecast, method=method, palbociclib_uM=dose, predicted_phospho_RB_ratio=ratio,
                fraction_source="inferred from other fixed-well palbociclib doses",
                molecular_training_doses_uM=source["training_doses"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="source", required=True)
    fractions = sub.add_parser("measured", help="Use measured fractions of nuclei above one shared pRB cutoff")
    for name in ("treated", "vehicle"):
        fractions.add_argument("--" + name + "-fraction", required=True, type=float,
                               help="Fraction in [0,1] above the control-derived pRB cutoff at 24 h")
    fractions.add_argument("--palbociclib-assay", action="store_true", help="Allow the palbociclib-only 35.5 h endpoint")
    drug = sub.add_parser("palbociclib", help="Use a stored held-dose molecular forecast")
    drug.add_argument("--dose-um", type=float, required=True, help="Palbociclib concentration in micromolar")
    drug.add_argument("--method", choices=METHODS, default="hill")
    for cmd in (fractions, drug):
        cmd.add_argument("--end-hour", type=float, required=True, choices=PALBO_HOURS, help="Hours from drug addition")
    args = cli.parse_args()
    parent_path = RESULTS / "rb_growth_gate_frozen.json.gz"
    parent = load(parent_path)
    try:
        if args.source == "measured":
            answer = measured(parent, args.treated_fraction, args.vehicle_fraction, args.end_hour, args.palbociclib_assay)
        else:
            calibrated = load(RESULTS / "rb_growth_gate_calibrated.json.gz")
            if calibrated["parent_sha256"] != digest(parent_path):
                raise ValueError("The marker and calibrated dose models came from different releases")
            answer = palbociclib(parent, calibrated, args.dose_um, args.end_hour, args.method)
    except ValueError as err:
        cli.error(str(err))
    print(json.dumps(answer, indent=2, allow_nan=False))

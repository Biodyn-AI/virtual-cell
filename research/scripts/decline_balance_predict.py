"""Forecast the treated/vehicle fold change between 24 h and a supported March assay clock."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from decline_balance_model import interpolate_dose
from decline_balance_shape import monotone
from lineage_clock import load


def predict(scores, frozen, drug, dose, hour, exclude_screen=None, marker_fraction=None):
    grids = [g for h, g in scores["grids"].items() if float(h) == hour]
    if len(grids) != 1:
        raise ValueError("Unsupported acquisition clock")
    doses = {r["dose"] for r in frozen["records"] if r["drug"] == drug}
    matches = [c for c in doses if dose > 0 and abs(math.log(c / dose)) <= math.log(1.01)]
    if len(matches) != 1:
        raise ValueError("Unknown or ambiguous drug dose")
    concentration = matches[0]
    hist = [r for r in grids[0]["rows"] if r["drug"] == drug and r["dose"] == concentration]
    if not hist or (exclude_screen is not None and exclude_screen not in {r["screen"] for r in hist}):
        raise ValueError("No matched-dose receiving acquisition or peer reference")
    (fixed,) = [r for r in frozen["records"] if r["drug"] == drug and r["dose"] == concentration]
    f = fixed["fractions"]["pRB"][1] if marker_fraction is None else marker_fraction
    if not 0 <= f <= 1:
        raise ValueError("Phospho-RB positive fraction must be between zero and one")
    f0 = frozen["vehicle"]["fractions"]["pRB"][1]
    h = hour - 24
    extra = math.expm1(frozen["hourly_rate"] * h)
    gate = math.log2((1 + f * extra) / (1 + f0 * extra))
    estimates = {}
    for measure in ("death_rate", "net_rate"):
        values = [
            interpolate_dose([(r["dose"], r[measure]) for r in records if r["drug"] == drug], concentration)
            for records in scores["reference_profiles"].values()
        ]
        if any(v is None for v in values):
            raise ValueError("No bracketing concentration in the independent donor assays")
        estimates[measure] = mean(values)
    # All molecular and mortality inputs are external to the March count acquisitions.
    # Only the empirical comparator reads matched March endpoints.
    historical = {}
    for row in grids[0]["rows"]:
        if row["drug"] == drug and row["screen"] != exclude_screen:
            historical.setdefault(row["dose"], []).append(row["observed"])
    ordered = sorted(historical)
    averages = [mean(historical[c]) for c in ordered]
    projected = monotone(averages)[ordered.index(concentration)]
    return dict(
        monotone_peers=projected,
        pRB=gate,
        pRB_minus_dye=gate - estimates["death_rate"] * h / math.log(2),
        donor_net=estimates["net_rate"] * h / math.log(2),
        peers=mean(r["observed"] for r in hist if r["screen"] != exclude_screen),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("drug")
    cli.add_argument("dose_um", type=float)
    cli.add_argument("end_hour", type=float)
    cli.add_argument("--exclude-screen", help="Omit this historical acquisition when replaying its predictions")
    cli.add_argument("--marker-fraction", type=float, help="Measured 24 h phospho-RB positive fraction")
    cli.add_argument("--scores", type=Path, default=Path("results/decline_balance_scores.json.gz"))
    cli.add_argument("--frozen", type=Path, default=Path("results/rb_growth_gate_frozen.json.gz"))
    args = cli.parse_args()
    forecasts = predict(
        load(args.scores),
        load(args.frozen),
        args.drug,
        args.dose_um,
        args.end_hour,
        args.exclude_screen,
        args.marker_fraction,
    )
    print(
        json.dumps(
            {"units": "log2 change in treated/control live count ratio from 24 h", "predictions": forecasts},
            indent=2,
            allow_nan=False,
        )
    )

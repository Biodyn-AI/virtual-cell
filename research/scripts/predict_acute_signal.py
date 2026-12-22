"""Predict six ERK or AKT ligand responses from unstimulated breast-cell measurements."""

import argparse
import gzip
import json
from math import isfinite, log2
from pathlib import Path
from statistics import mean

SUBTYPES = ("normal", "TNBC", "HER2amp", "HR+")
CONDITIONS = [(dose, minute) for dose in (1, 100) for minute in (10, 30, 90)]


def predict(block, cell, marker):
    baseline = cell.get("controls", {}).get(marker)
    if (
        not isinstance(baseline, (int, float))
        or not isfinite(baseline)
        or baseline <= 0
    ):
        raise ValueError(
            f"Expected a positive untreated {marker} assay reading in source units"
        )
    if cell.get("subtype") not in SUBTYPES:
        raise ValueError(f"Expected one of {SUBTYPES}")
    abundance = cell.get("abundances", {})
    values = {}
    for model, fit in block["fits"].items():
        row = [log2(baseline), *(float(cell["subtype"] == s) for s in SUBTYPES)]
        for field in fit["fields"]:
            v = abundance.get(field)
            if v is not None and (not isinstance(v, (int, float)) or not isfinite(v)):
                raise ValueError(f"Invalid basal measurement for {field}")
            row.append(log2(v) if v is not None and v > 0 else None)
        if (
            not len(row)
            == len(fit["center"])
            == len(fit["median"])
            == len(fit["scale"])
        ):
            raise ValueError("Invalid frozen feature dimensions")
        z = [
            ((x if x is not None else med) - mu) / sd
            for x, med, mu, sd in zip(row, fit["median"], fit["center"], fit["scale"])
        ]
        if (
            len(fit["coefficients"]) != 6
            or len(fit["intercepts"]) != 6
            or any(len(coefs) != len(z) for coefs in fit["coefficients"])
        ):
            raise ValueError("Invalid held-condition dimensions")
        values[model] = [
            b + sum(s * x for s, x in zip(slopes, z))
            for b, slopes in zip(fit["intercepts"], fit["coefficients"])
        ]
    return {
        **values,
        "donor_chosen": values[block["donor_choice"]],
        "equal_combination": [mean(column) for column in zip(*values.values())],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assay", required=True, choices=("ELISA", "microscopy"))
    cli.add_argument("--ligand", required=True)
    cli.add_argument("--marker", required=True, choices=("pAkt", "pErk"))
    cli.add_argument(
        "--cell-json",
        type=Path,
        help="Basal profile in the same units as the corresponding HMS assay",
    )
    cli.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "results/acute_signal_coefficients.json.gz",
    )
    args = cli.parse_args()
    with gzip.open(args.model, "rt") as stream:
        release = json.load(stream)
    if args.ligand not in release["fits"][args.assay]:
        cli.error("Unknown ligand in this assay")
    profile = (
        json.loads(args.cell_json.read_text())
        if args.cell_json
        else release["MCF10A_profile"][args.assay]
    )
    predictions = predict(
        release["fits"][args.assay][args.ligand][args.marker], profile, args.marker
    )
    print(
        json.dumps(
            {
                "study": args.assay,
                "ligand": args.ligand,
                "marker": args.marker,
                "units": "log2 stimulated/unstimulated",
                "dose_ng_ml_and_minutes": CONDITIONS,
                "predictions": predictions,
            },
            indent=2,
            allow_nan=False,
        )
    )

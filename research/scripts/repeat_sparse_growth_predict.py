"""Forecast 72-hour mean nuclear counts from physical 24- and 48-hour dose measurements."""

import argparse
import csv
import gzip
import hashlib
import io
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from repeat_sparse_growth import FIELDS, dose_groups, features, model_bank

MODEL = "kinetics_and_direct_ridge"
HISTORY_SHA256 = "98bf2ef28c4dfb94977e0bbcc2b21a792eeac6f9659728ac4a8905567bf5e110"
REQUIRED = [*FIELDS, "well", "count24", "count48"]
LATER = {
    "count72",
    "count_72",
    "count72h",
    "count_72h",
    "target",
    "future",
    "truth",
    "forecast_count72",
    "forecast_log2_change",
}


def read_measurements(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if len(set(header)) != len(header):
        raise ValueError("Duplicate column names")
    if {s.strip().lower() for s in header} & LATER:
        raise ValueError("Input contains a future outcome or forecast column")
    if missing := set(REQUIRED) - set(header):
        raise ValueError("Missing physical fields: " + ", ".join(sorted(missing)))
    use = REQUIRED + (["acquisition"] if "acquisition" in header else [])
    text = {k: str for k in use if k not in ("dose", "count24", "count48")}
    return pd.read_csv(path, usecols=use, dtype=text, keep_default_na=False)


def group_physical(measured):
    if measured.empty:
        raise ValueError("No physical measurements supplied")
    if {str(s).lower() for s in measured} & LATER:
        raise ValueError("Input contains a future outcome or forecast column")
    if missing := set(REQUIRED) - set(measured):
        raise ValueError("Missing physical fields: " + ", ".join(sorted(missing)))
    wells = measured.copy()
    optional = ["acquisition"] if "acquisition" in wells else []
    for key in ["site", "plate", "line", "drug", "well", *optional]:
        if wells[key].isna().any():
            raise ValueError("Empty identifier in " + key)
        wells[key] = wells[key].astype(str).str.strip()
        if wells[key].eq("").any():
            raise ValueError("Empty identifier in " + key)
    if wells.duplicated(["site", "plate", "line", "well", *optional]).any():
        raise ValueError(
            "Repeated physical well and acquisition; each row must identify a distinct measured well"
        )
    for key in ("dose", "count24", "count48"):
        wells[key] = pd.to_numeric(wells[key], errors="raise")
        if not (np.isfinite(wells[key]) & wells[key].ge(0)).all():
            raise ValueError(f"{key} must be finite and nonnegative")
    return dose_groups(wells, wells[["count24", "count48"]], None)


def predict(measured, archive):
    grouped = group_physical(measured)
    receiving = grouped.copy()
    # The registered runner read these group statistics from an intermediate CSV.
    # Apply the same decimal conversion before prediction, preserving physical IDs as strings.
    numeric = ["dose", "count24", "count48", "sd48"]
    receiving[numeric] = pd.read_csv(io.StringIO(grouped[numeric].to_csv(index=False)))
    historical = archive.copy()
    # Separate physical group identities even if a future assay reuses all legacy labels.
    historical["site"] = "history/" + historical.site.astype(str)
    receiving["site"] = "input/" + receiving.site.astype(str)
    frame = pd.concat([historical, receiving], ignore_index=True)
    query = np.arange(len(frame)) >= len(historical)
    train = ~query & frame.dose.gt(0).to_numpy() & frame.scored.gt(0).to_numpy()
    predictions, _ = model_bank(features(frame), frame, train, query)
    rate = predictions[MODEL]
    result = grouped[[*FIELDS, "replicates", "count24", "count48"]].copy()
    result["forecast_log2_change"] = rate
    result["forecast_count72"] = np.maximum(0, (result.count48 + 1) * np.exp2(rate) - 1)
    if (
        not np.isfinite(result[["forecast_log2_change", "forecast_count72"]])
        .all()
        .all()
    ):
        raise ValueError("Forecast exceeds numeric range")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "wells", type=Path, help="CSV or CSV.GZ with one row per physical measurement"
    )
    cli.add_argument(
        "--history",
        type=Path,
        default=Path(__file__).with_name("development.csv.gz"),
        help="Released historical development.csv.gz (defaults to the copy beside this script)",
    )
    cli.add_argument(
        "--output",
        type=Path,
        help="Output CSV. With no path, write forecasts to stdout.",
    )
    args = cli.parse_args()
    try:
        if args.output and args.output.resolve() in {
            args.history.resolve(),
            args.wells.resolve(),
        }:
            raise ValueError("Output must differ from its inputs")
        if hashlib.sha256(args.history.read_bytes()).hexdigest() != HISTORY_SHA256:
            raise ValueError(
                "Historical training table does not match the released checksum"
            )
        forecasts = predict(read_measurements(args.wells), pd.read_csv(args.history))
        if args.output:
            with tempfile.NamedTemporaryFile(
                dir=args.output.parent,
                mode="w",
                encoding="utf-8",
                newline="",
                delete=False,
            ) as out:
                saved = Path(out.name)
            try:
                forecasts.to_csv(
                    saved,
                    index=False,
                    compression=(
                        {"method": "gzip", "mtime": 0}
                        if args.output.suffix == ".gz"
                        else None
                    ),
                )
                saved.replace(args.output)
            finally:
                saved.unlink(missing_ok=True)
        else:
            forecasts.to_csv(sys.stdout, index=False)
    except (OSError, ValueError) as error:
        cli.exit(2, f"{cli.prog}: {error}\n")


if __name__ == "__main__":
    main()

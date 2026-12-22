"""Rebind already blinded native estimates to the corrected physical background labels."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from repeat_replicate_growth_phenopop import CONTEXT, digest, physical_curves

ORIGINAL = "7c4bb3449b561e0dc625894575c2a8faea9adbb1b75322272d8d68782084c3b3"
CORRECTED = "3274eaac312ca25e039b0ecb087399ba467bd551ea6eb4a8bf5d9b67d12990e0"
CONDITION = ["site", "cohort", "plate", "line"]


def validate_wells(before, after):
    keys = [*CONDITION, "acquisition", "well"]
    a, b = [
        x.set_index(keys, verify_integrity=True).sort_index() for x in (before, after)
    ]
    if not a.drop(columns="background").equals(b.drop(columns="background")):
        raise ValueError("Physical identifiers or measured data changed")
    changed = a.background.ne(b.background)
    allowed = (a.index.get_level_values("site") == "Nyman") & (
        a.index.get_level_values("cohort") == "Nyman validation"
    )
    if (changed & ~allowed).any():
        raise ValueError("Unauthorised background change")
    mapping = {}
    for k, rows in after.groupby(CONDITION):
        if rows.background.nunique() != 1:
            raise ValueError("Ambiguous physical acquisition")
        mapping[k] = rows.background.iloc[0]
    return mapping


def rebind(folder, source):
    v1 = source / "early_nuclear_counts_before_background_correction.csv"
    v2 = source / "early_nuclear_counts.csv"
    if (digest(v1), digest(v2)) != (ORIGINAL, CORRECTED):
        raise ValueError("Source file hash mismatch")
    source_receipt = source / "frozen_source_registry.json"
    registry_hash = digest(source_receipt)
    if (
        registry_hash
        != "b0d88b924bc861995690602ea911215a282456b7c98a6be52a76735181ecb752"
        or json.loads(source_receipt.read_text())["early_sha256"] != CORRECTED
    ):
        raise ValueError(
            "Frozen cohort registry does not bind the corrected physical inputs"
        )
    a, b = [pd.read_csv(x, dtype=str, keep_default_na=False) for x in (v1, v2)]
    mapping = validate_wells(a, b)

    def curves(frame):
        x = frame.copy()
        for k in ("dose", "count24", "count48"):
            x[k] = pd.to_numeric(x[k])
        return list(physical_curves(x))

    old_curves = json.loads((folder / "curve_inputs.json").read_text())["curves"]
    new_curves = curves(b)

    def stable(c):
        return tuple(
            v for i, v in enumerate(c["curve"]) if i != CONTEXT.index("background")
        )

    old = {stable(c): c for c in old_curves}
    new = {stable(c): c for c in new_curves}
    if set(old) != set(new):
        raise ValueError("Changed physical dose curve")
    for key, c in old.items():
        for field in ("control_drug", "control_wells", "dose", "wells"):
            if c[field] != new[key][field]:
                raise ValueError("Different receiving control or doses")
        for field in ("count24", "count48"):
            # Compare the exact decimal ingest used in the original early table projection.
            np.testing.assert_array_equal(c[field], new[key][field])
    archive = folder / "original_projection"
    archive.mkdir(exist_ok=True)
    for name in ("forecasts.csv.gz", "per_acquisition.csv.gz", "coverage.json"):
        if not (archive / name).exists():
            shutil.copyfile(folder / name, archive / name)
    rowcounts = {}
    for label in ("forecasts", "per_acquisition"):
        name = label + ".csv.gz"
        input_path = archive / name
        with gzip.open(input_path, "rt", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = list(reader)
        before = [row.copy() for row in rows]
        for row in rows:
            row["background"] = mapping[tuple(row[k] for k in CONDITION)]
        # Keep every floating-point serialization from the first issuance byte for byte.
        payload = io.StringIO(newline="")
        writer = csv.DictWriter(payload, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        dest = folder / name
        dest.write_bytes(gzip.compress(payload.getvalue().encode(), mtime=0))
        with gzip.open(dest, "rt", newline="") as f:
            actual = list(csv.DictReader(f))
        comparable = [k for k in fields if k != "background"]
        if any(
            [a[k] for k in comparable] != [b[k] for k in comparable]
            for a, b in zip(before, actual, strict=True)
        ):
            raise ValueError("Forecast serialization or ordering changed")
        rowcounts[label] = {
            "rows": len(before),
            "exact_native_predictions": len(before)
            * len([k for k in fields if k.startswith("phenopop/")]),
            "sha256": digest(dest),
        }
    coverage = json.loads((archive / "coverage.json").read_text())
    coverage.update(
        input_sha256=CORRECTED,
        original_input_sha256=ORIGINAL,
        forecast_sha256=digest(folder / "forecasts.csv.gz"),
    )
    (folder / "coverage.json").write_text(
        json.dumps(coverage, indent=2, ensure_ascii=False) + "\n"
    )
    receipt = {
        "original_input_sha256": ORIGINAL,
        "corrected_input_sha256": CORRECTED,
        "source_registry_sha256": registry_hash,
        "physical_rows": len(a),
        "corrected_validation_backgrounds": int(a.background.ne(b.background).sum()),
        "same_physical_curves": len(old),
        "seed_identity": "Frozen original curve identifier includes validation plate and original background string.",
        "forecast_comparison": rowcounts,
        "coverage_sha256": digest(folder / "coverage.json"),
    }
    (folder / "revised_inputs.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n"
    )
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("source", type=Path)
    args = cli.parse_args()
    print(json.dumps(rebind(args.folder, args.source), ensure_ascii=False))

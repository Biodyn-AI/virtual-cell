"""Reconcile the saved Wave blank mask against original optical and exported rates."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from repeat_dry_mass_score import immutable
from repeat_fibroblast_respiration_data import sha
from repeat_fibroblast_respiration_native import apply_saved_reference, measured_rates

DEVELOPMENT = {
    "20181002/V0299928715V",
    "20201203/V0176131918V",
    "20201217/V0176531918V",
    "20181017/V0236625016V",
    "20171106/V0018828715V",
}


def summarize(errors):
    if not len(errors):
        return {"n": 0}
    return {
        "n": len(errors),
        "median": float(np.median(errors)),
        "q99": float(np.quantile(errors, 0.99)),
        "maximum": float(np.max(errors)),
    }


def inspect_reference(raw):
    # Only the plate map and the saved analytical configuration are examined here.
    return apply_saved_reference(ET.fromstring(gzip.decompress(raw)))


def run(root, primary):
    old = json.loads((root / "wave_concordance.json").read_text())
    original = {}
    for name, digest in old["raw_error_files"].items():
        if sha(root / name) != digest:
            raise ValueError("Original concordance changed")
        for line in (root / name).read_text().splitlines():
            row = json.loads(line)
            original[row["plate"], row["measurement"]] = row["errors"]
    roster = {}
    with (primary / "Columbia/early.csv").open() as stream:
        for row in csv.DictReader(stream):
            roster.setdefault(row["plate"], []).append(row)
    with (primary / "Columbia/calibration_cycles.csv").open() as stream:
        calibration = {r["well_id"]: r for r in csv.DictReader(stream)}
    registry = json.loads((primary / "Columbia/source_registry.json").read_text())[
        "matched_plates"
    ]
    all_errors = {"development": [], "other": []}
    panels = {}
    native = primary / "source/Columbia/Seahorse_bioenergetics_raw_data.zip"
    changed_errors = {}
    with zipfile.ZipFile(native) as archive:
        for plate in sorted({p for p, _ in original}):
            meta = registry[plate]
            raw = archive.read(meta["originals"][0])
            try:
                ref = inspect_reference(raw)
            except ValueError as exc:
                ref = {"unsupported": str(exc)}
            for cycles in meta["config"]["stages"]:
                key = (plate, cycles[-1])
                if key not in original:
                    continue
                panel = plate + "/" + str(cycles[-1])
                previous = original[key]
                info = {**ref, "default_pairs": len(previous)}
                if "unsupported" in ref:
                    errors = []
                elif ref["selected_blank_indices"] == ref["blank_indices"]:
                    # Same physical blank set implies identical Rust input and result.
                    errors = previous
                    info["identical_reference"] = True
                else:
                    readings, _ = measured_rates(raw, cycles[-1], saved_reference=True)
                    early = cycles == meta["config"]["stages"][0]
                    reported = {
                        (r["well"], cycle): float(
                            r["basal" + str(i)]
                            if early
                            else calibration[r["well_id"]]["cycle" + str(i)]
                        )
                        for r in roster[plate]
                        for i, cycle in enumerate(cycles)
                    }
                    errors = [
                        abs(r["ocr"] - reported[r["well"], r["cycle"]])
                        for r in readings
                        if (r["well"], r["cycle"]) in reported
                        and np.isfinite(reported[r["well"], r["cycle"]])
                    ]
                    changed_errors[panel] = errors
                    info["identical_reference"] = False
                panels[panel] = {**info, **summarize(errors)}
                all_errors["development" if plate in DEVELOPMENT else "other"].extend(
                    errors
                )
    if len(panels) != old["panels"]:
        raise ValueError("Registered comparison panel missing")
    combined = summarize(all_errors["development"] + all_errors["other"])
    same_coverage = all(x["n"] == x["default_pairs"] for x in panels.values())
    external = {
        p.name: {"sha256": sha(p), **inspect_reference(p.read_bytes())}
        for p in sorted((root / "pittsburgh").glob("*.asyr"))
    }
    if len(external) != 6:
        raise ValueError("Third-site physical roster changed")
    immutable(root / "wave_saved_reference_changed_errors.json", changed_errors)
    output = {
        "all": combined,
        "by_development_status": {k: summarize(v) for k, v in all_errors.items()},
        "same_numeric_coverage": same_coverage,
        "panels": panels,
        "pittsburgh": external,
        "pittsburgh_identical_references": all(
            v["blank_indices"] == v["selected_blank_indices"] for v in external.values()
        ),
        "passed_registered_tolerance": bool(
            same_coverage and combined["median"] <= 0.2 and combined["q99"] <= 1
        ),
        "original_reader_sha256": sha(root / "wave_concordance.json"),
        "protocol_sha256": sha(root / "selected_view_validation_plan.md"),
        "source_sha256": sha(native),
        "changed_errors_sha256": sha(root / "wave_saved_reference_changed_errors.json"),
    }
    immutable(root / "wave_concordance_corrected.json", output)
    print(
        {k: v for k, v in output.items() if k not in ("panels", "pittsburgh")},
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("primary", type=Path)
    args = parser.parse_args()
    run(args.root, args.primary)

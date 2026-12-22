"""Reassemble Sanger and Helsinki neighboring wells from measured dose coordinates."""

import argparse
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_matrix_viability_repeat_score import verify_release


def exact_design(first, second, dose_a, dose_b):
    return tuple(sorted(((first, Decimal(dose_a)), (second, Decimal(dose_b)))))


def verify_repeat_design(matrix, root):
    roster = pd.read_csv(root / "Sanger_roster.csv.gz").set_index("id")
    links = pd.read_csv(root / "repeat_metadata.csv.gz")
    targets = roster.loc[links.id.unique()]
    if targets.anchor.any():
        raise ValueError("A repeat is linked to a calibration well")
    archive = matrix / "sanger_metadata/matrix_well_stats_GDSC_007_010_plus_Spiper1.zip"
    fields = [
        "MASTER_CELL_ID",
        "lib1_drug_id",
        "lib2_drug_id",
        "lib1_conc",
        "lib2_conc",
    ]
    designs = {}
    with zipfile.ZipFile(archive) as source:
        for name in sorted(set(links.source) | set(targets.source)):
            needed = set(links.loc[links.source == name, "record"]) | set(
                targets.loc[targets.source == name, "center_row"]
            )
            # Parse original concentration strings. Decimal equality accepts a
            # different written exponent, while distinguishing nearby actual doses.
            with source.open(name) as stream:
                design = pd.read_csv(
                    stream,
                    usecols=fields,
                    dtype=str,
                    keep_default_na=False,
                    skiprows=lambda line, needed=needed: line > 0
                    and line - 1 not in needed,
                )
            if len(design) != len(needed):
                raise ValueError("Missing physical repeat design row")
            for record, (cell, a, b, ca, cb) in zip(
                sorted(needed), design[fields].itertuples(index=False, name=None)
            ):
                designs[name, record] = (cell, exact_design(a, b, ca, cb))
    for row in links.itertuples():
        target = targets.loc[row.id]
        if designs[row.source, row.record] != designs[target.source, target.center_row]:
            raise ValueError(
                f"Native cell, drug identifiers or exact doses differ for {row.id}"
            )
    return {
        "matched_query_to_reference_links": len(links),
        "unique_additional_physical_wells": len(
            links.drop_duplicates(["source", "record"])
        ),
        "physically_registered_query_wells": len(targets),
        "source_design_rows_read": len(designs),
        "exact_native_cell_drug_ids_and_decimal_doses": len(links),
        "response_fields_read": 0,
    }


def source_features(frame):
    ax, bx = sorted(frame.a.unique()), sorted(frame.b.unique())
    if len(ax) != 3 or len(bx) != 3 or len(frame) != 8:
        raise ValueError("Expected eight measured neighbors around an interior point")
    if set(zip(frame.a, frame.b)) != {(a, b) for a in ax for b in bx} - {
        (ax[1], bx[1])
    }:
        raise ValueError("Incorrect physical dose coordinates")
    by_dose = frame.sort_values(["a", "b"])
    return np.r_[
        by_dose.response,
        by_dose.groupby("a").single_a.median(),
        by_dose.groupby("b").single_b.median(),
        ax,
        bx,
    ]


def xlsx_wells(path, allowed):
    # Select the registered original rows before interpreting any response.
    fields = {"Conc1": "a", "Conc2": "b", "Response": "response"}
    lookup = {}
    with zipfile.ZipFile(path) as book:
        strings = [
            "".join(n.itertext())
            for n in ET.fromstring(book.read("xl/sharedStrings.xml"))
        ]
        with book.open("xl/worksheets/sheet1.xml") as stream:
            for _, row in ET.iterparse(stream):
                if row.tag.rsplit("}", 1)[-1] != "row":
                    continue
                n = int(row.attrib["r"])
                if n == 1:
                    headers = {
                        re.sub(r"\d+$", "", c.attrib["r"]): fields[
                            strings[int(c.findtext("{*}v"))]
                        ]
                        for c in row
                        if c.attrib.get("t") == "s"
                        and strings[int(c.findtext("{*}v"))] in fields
                    }
                elif n in allowed:
                    record = {
                        headers[key]: float(c.findtext("{*}v"))
                        for c in row
                        if (key := re.sub(r"\d+$", "", c.attrib["r"])) in headers
                    }
                    lookup[n] = record
                row.clear()
    frame = pd.DataFrame.from_dict(lookup, orient="index")
    frame[["a", "b"]] /= 1000
    if path.name.startswith("18_"):
        frame["response"] = 100 - frame.response
    return frame


def audit(matrix, root, with_truth):
    if with_truth:
        verify_release(root)
    report = {}
    for site in ("Sanger", "Helsinki"):
        roster = pd.read_csv(root / f"{site}_roster.csv.gz")
        with np.load(root / f"{site}_inputs.npz") as source:
            x, y = source["x"], source["y"].copy()
            if (
                source["ids"].tolist() != roster.id.tolist()
                or np.isfinite(y[~roster.anchor]).any()
            ):
                raise ValueError("Unmasked or different physical cohort")
        if with_truth:
            with np.load(root / f"{site}_truth.npz") as measured:
                idx = pd.Series(measured["y"], index=measured["ids"])
                y[~roster.anchor] = idx.loc[roster.loc[~roster.anchor, "id"]].to_numpy()
        comparisons = 0
        worst = 0.0
        centers = 0
        used = 0
        for name, group in roster.groupby("source", sort=False):
            near = [f"neighbor{i}" for i in range(8)]
            needed = set(group[near].to_numpy().ravel()) | set(
                group.loc[group.anchor | with_truth, "center_row"]
            )
            if not with_truth and needed & set(group.loc[~group.anchor, "center_row"]):
                raise ValueError("Held coordinate in blind quality control")
            if site == "Sanger":
                archive = (
                    matrix
                    / "sanger_metadata/matrix_well_stats_GDSC_007_010_plus_Spiper1.zip"
                )
                with zipfile.ZipFile(archive) as blob, blob.open(name) as stream:
                    original = pd.read_csv(
                        stream,
                        usecols=[
                            "lib1_conc",
                            "lib2_conc",
                            "lib1_y",
                            "lib2_y",
                            "inhibition",
                        ],
                        skiprows=lambda line, needed=needed: line != 0
                        and (line - 1) not in needed,
                    )
                original.index = sorted(needed)
                raw = original.rename(
                    columns={
                        "lib1_conc": "a",
                        "lib2_conc": "b",
                        "lib1_y": "single_a",
                        "lib2_y": "single_b",
                        "inhibition": "response",
                    }
                )
                for col in ("single_a", "single_b", "response"):
                    raw[col] = 100 * (1 - raw[col])
            else:
                monos = [f"mono_{s}{j}" for s in ("a", "b") for j in range(3)]
                needed.update(group[monos].to_numpy().ravel())
                raw = xlsx_wells(matrix / "external_metadata/helsinki" / name, needed)
            if set(raw.index) != needed:
                raise ValueError("Different receiving source rows")
            used += len(needed)
            for row in group.itertuples():
                notes = raw.loc[[getattr(row, c) for c in near]].copy()
                if site == "Helsinki":
                    mono = raw.loc[[getattr(row, c) for c in monos]]
                    notes["single_a"] = notes.a.map(
                        mono[mono.b == 0].set_index("a").response
                    )
                    notes["single_b"] = notes.b.map(
                        mono[mono.a == 0].set_index("b").response
                    )
                reference = source_features(notes)
                observed = x[row.Index]
                if row.anchor or with_truth:
                    reference = np.r_[reference, raw.at[row.center_row, "response"]]
                    observed = np.r_[observed, y[row.Index]]
                    centers += 1
                if not np.allclose(
                    reference, observed, equal_nan=True, rtol=0, atol=1e-8
                ):
                    raise ValueError(f"{site} receiving source differs for {row.id}")
                worst = max(worst, float(np.nanmax(abs(reference - observed))))
                comparisons += len(reference)
        report[site] = {
            "physical_matrices": len(roster),
            "source_rows": used,
            "values_compared": comparisons,
            "calibration_centers": int(roster.anchor.sum()),
            "held_centers_read": centers - int(roster.anchor.sum()),
            "largest_absolute_error": worst,
        }
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("matrix", type=Path)
    cli.add_argument("root", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--released", action="store_true")
    mode.add_argument("--repeat-design", action="store_true")
    args = cli.parse_args()
    if args.repeat_design:
        file = "exact_repeat_dose_audit.json"
        report = verify_repeat_design(args.matrix, args.root)
    else:
        file = (
            "source_verification.json"
            if args.released
            else "source_verification_blind.json"
        )
        report = audit(args.matrix, args.root, args.released)
    (args.root / file).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

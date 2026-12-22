"""Cross-check sealed grid records against two independent readers of the original studies."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from openpyxl import load_workbook

SITES = ("1A", "FF", "FG", "Merck")


def audit(root, unlocked):
    selected = {}
    expected = {}
    summary = {}
    for site in SITES:
        with gzip.open(root / f"{site}_roster.csv.gz", "rt") as source:
            rows = list(csv.DictReader(source))
        with np.load(root / f"{site}_inputs.npz") as inputs:
            values = dict(zip(inputs["ids"], inputs["x"]))
            train = dict(zip(inputs["ids"], inputs["y"]))
        held = {}
        if unlocked:
            with np.load(root / f"{site}_truth.npz") as source:
                held = dict(zip(source["ids"], source["y"]))
        study = "Merck" if site == "Merck" else "NCI"
        take = selected.setdefault(study, {})
        counts = {
            "calibration": 0,
            "held": 0,
            "neighbor_readings": 0,
            "center_readings": 0,
            "max_difference": 0.0,
        }
        for role in ("True", "False"):
            eligible = [r for r in rows if r["anchor"] == role]
            for i in np.linspace(0, len(eligible) - 1, 12, dtype=int):
                row = eligible[i]
                counts["calibration" if role == "True" else "held"] += 1
                ids = row["id"]
                curve = values[ids]
                for j, index in enumerate([0, 1, 2, 3, 5, 6, 7, 8]):
                    take[int(row[f"r{j}"])] = (site, row, index, float(curve[j]))
                    counts["neighbor_readings"] += 1
                if role == "True" or unlocked:
                    take[int(row["center"])] = (
                        site,
                        row,
                        4,
                        train[ids] if role == "True" else held[ids],
                    )
                    counts["center_readings"] += 1
                elif np.isfinite(train[ids]):
                    raise ValueError("Held center disclosed")
                expected[ids] = []
        summary[site] = counts

    def check(study, number, values):
        site, entry, position, expected_value = selected[study].pop(number)
        if study == "NCI":
            assay, plate, line, a, b = (
                values[k] for k in ("STUDY", "PLATE", "CELLNAME", "NSC1", "NSC2")
            )
            if values["SCREENER"] != site or plate not in entry["plate"].split("|"):
                raise ValueError("Wrong laboratory or physical plate")
            coordinates = (float(values["CONC1"]), float(values["CONC2"]))
            value = float(values["PERCENTGROWTH"])
        else:
            assay, line, a, dose_a, b, dose_b = values[:6]
            assay = str(assay)
            coordinates = (float(dose_a), float(dose_b))
            finite = [
                float(v)
                for v in values[7:11]
                if isinstance(v, (float, int)) and np.isfinite(v)
            ]
            value = 100 * np.mean(finite) if finite else np.nan
        if [assay, line, a, b] != [
            entry[k] for k in ("experiment", "line", "first", "second")
        ]:
            raise ValueError("Wrong deposited physical matrix")
        if not np.isclose(value, expected_value, equal_nan=True, rtol=0, atol=1e-10):
            raise ValueError("Mismatch in deposited well")
        if np.isfinite(value):
            summary[site]["max_difference"] = max(
                summary[site]["max_difference"], float(abs(value - expected_value))
            )
        expected[entry["id"]].append((position, coordinates))

    with (
        zipfile.ZipFile(root / "source/ComboDrugGrowth_Nov2017.zip") as archive,
        archive.open(archive.namelist()[0]) as source,
    ):
        for i, row in enumerate(csv.DictReader(io.TextIOWrapper(source))):
            if i in selected["NCI"]:
                check("NCI", i, row)
    with (root / "source/oneil_combination.xls").open("rb") as source:
        w = load_workbook(source, read_only=True, data_only=True)
        for i, row in enumerate(
            w.active.iter_rows(min_row=2, max_col=11, values_only=True)
        ):
            if i in selected["Merck"]:
                check("Merck", i, row)
        w.close()
    if any(selected.values()):
        raise ValueError("An issued well is missing from the source")
    for points in expected.values():
        u, v = (sorted(set(x[1][k] for x in points)) for k in (0, 1))
        if len(u) != 3 or len(v) != 3:
            raise ValueError("Raw matrix is not three-by-three")
        if any(
            (u.index(a) * 3 + v.index(b)) != position for position, (a, b) in points
        ):
            raise ValueError(
                "Neighborhood orientation disagrees with raw concentrations"
            )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--released", action="store_true")
    args = p.parse_args()
    res = audit(args.root, args.released)
    name = "raw_audit.json" if args.released else "blinded_raw_audit.json"
    (args.root / name).write_text(json.dumps(res, indent=2) + "\n")
    print(res)

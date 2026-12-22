"""Reproject six released Ector drug screens onto their documented post-treatment clocks."""

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from count_external_onset_breast import FILES, count_headers
from openpyxl import load_workbook

# The source notes specify the drug-addition minute separately for each culture.
TIMES = {
    "20220204_DR_HCC1143": "20:30",
    "20220204_DR_HCC1806": "20:45",
    "20220204_DR_MDAMB231": "21:00",
    "20220317_DR_HCC1143": "16:35",
    "20220317_DR_HCC1806": "16:55",
    "20220317_DR_MDAMB468": "17:15",
}


def headers(values):
    sel = {}
    controls = {}
    for i, label in enumerate(count_headers(values)):
        if not isinstance(label, str) or "Std Dev" in label:
            continue
        vehicle = re.fullmatch(
            r"(?:(\d+(?:\.\d+)?)% DMSO|DMSO (\d+(?:\.\d+)?)%) \(([A-H]\d+(?:[-=][A-H]\d+)?)\)",
            label.strip(),
        )
        if vehicle:
            pct = vehicle[1] or vehicle[2]
            well = vehicle[3]
            background = f"DMSO {pct}%"
            col = re.search(r"\d+", well)[0]
            controls[col] = background
            sel[i] = (background, 0.0, well, background)
    for i, label in enumerate(count_headers(values)):
        if not isinstance(label, str):
            continue
        m = re.fullmatch(
            r"([A-Za-z0-9-]+) ([\d.eE+-]+) µM \(([A-H](\d+))\)", label.strip()
        )
        if not m:
            continue
        drug, dose, well, col = m.groups()
        if col in controls:
            background = controls[col]
        elif len(set(controls.values())) == 1:
            background = next(iter(controls.values()))
        else:
            background = "unmatched solvent, column " + col
        drug = "5-Fluorouracil" if drug in ("5-FU", "5FU", "5-Fluorouracil") else drug
        sel[i] = (drug, float(dose), well, background)
    wells = [v[2] for v in sel.values()]
    sel = {i: v for i, v in sel.items() if not (v[1] == 0 and wells.count(v[2]) > 1)}
    if len({v[2] for v in sel.values()}) != len(sel):
        raise ValueError("Repeated original physical well")
    return sel


def historical_clock(dates, origin):
    t = np.array([(date - origin).total_seconds() / 3600 for date in dates])
    if len(t) < 3 or (np.diff(t) <= 0).any():
        raise ValueError("Invalid historical time grid")
    targets = np.array([24, 48, 72])
    right = np.searchsorted(t, targets, side="left")
    if (right == 0).any() or (right == len(t)).any():
        raise ValueError("Missing bracketing time samples")
    left = right - 1
    if (t[right] - t[left] > 2.1).any():
        raise ValueError("Historical interpolation gap exceeds two hours")
    frac = (targets - t[left]) / (t[right] - t[left])
    return targets, left, right, frac


def extract(folder, out):
    records = []
    audit = []
    for name, value in FILES.items():
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != value:
            raise ValueError("Historical source changed")
        book = load_workbook(path, read_only=True, data_only=True)
        origin = datetime.strptime(  # noqa: DTZ007 -- source workbook has local naive microscope times
            path.stem[:8] + " " + TIMES[path.stem], "%Y%m%d %H:%M"
        )
        for sheet in ("CellNr_1", "CellNr_2"):
            it = iter(book[sheet].values)
            notes = []
            for row in it:
                if row[0] == "Date Time":
                    break
                if isinstance(row[0], str):
                    notes.append(row[0])
            if not any("Nucleus Count (Per Image)" in x for x in notes):
                raise ValueError("Incorrect endpoint")
            sel = headers(row)
            values = [r for r in it if isinstance(r[0], datetime)]
            dates = [r[0] for r in values]
            targets, left, right, frac = historical_clock(dates, origin)
            plate = path.stem + "/" + sheet
            audit.append(
                {
                    "file": name,
                    "sha256": value,
                    "sheet": sheet,
                    "posted_treatment_time": origin.isoformat(),
                    "vessel": notes[0],
                    "source_treatment_note": [n for n in notes if "treat" in n.lower()],
                    "source_times": [
                        [dates[i].isoformat(), dates[j].isoformat()]
                        for i, j in zip(left, right)
                    ],
                    "wells": len(sel),
                }
            )
            for col, (drug, dose, well, background) in sel.items():
                lo = np.array([values[j][col] for j in left], float)
                hi = np.array([values[j][col] for j in right], float)
                counts = lo + (hi - lo) * frac
                if not np.isfinite(counts).all() or (counts < 0).any():
                    raise ValueError("Invalid historical nucleus count")
                records.append(
                    {
                        "site": "Ector",
                        "plate": plate,
                        "line": path.stem.split("_")[-1],
                        "drug": drug,
                        "dose": dose,
                        "well": well,
                        "acquisition": plate,
                        "background": background,
                        "replicate_type": "separate imaging plate",
                        "measurement_scale": "nuclei per image",
                        "source_id": path.stem,
                        "fields": "original mean count per image",
                        **{
                            f"count{h}": v for h, v in zip(targets, counts, strict=True)
                        },
                    }
                )
        book.close()
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(records).to_csv(out / "ector_historical_physical.csv.gz", index=False)
    (out / "ector_source_review.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("deposits", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    extract(a.deposits, a.out)

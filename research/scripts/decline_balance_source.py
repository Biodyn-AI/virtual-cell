"""Read physical count observations and independent fluorescent death assays."""

from collections import defaultdict
from statistics import mean
import math

import numpy as np
from openpyxl import load_workbook

from decline_balance_model import death_rate
from hms48_source import archive_rows
from rb_growth_gate_score import LIVE
from rb_independent_division import digest

GATE_SHA = "d930a606b13a3ed6accc3609902fd2c82d88f6481be29f08f1dce5400f60a4a8"
DYE_SHA = "356626a49074295884e517b5b71669a4e600f20666fc7fa1c1c73cdc3a71fbc9"
OPERATORS = {
    "A": "00a91a627e3e1774146e2c989af67e12f66e0271bba851b21b2417b0081b3769",
    "B": "7895af5f1885fe32ab82a805991ec1c1243d2dae9833b7cbe1bd50a4b3f98d39",
}


def read_march(folder, accession):
    path = folder / f"LDS-{accession}.tar.gz"
    if digest(path) != LIVE[accession]:
        raise ValueError("March live recording changed")
    samples = defaultdict(lambda: defaultdict(list))
    controls = defaultdict(set)
    for r in archive_rows(folder, accession, accession + 18901):
        name = r["Small Molecule Name"]
        if not name:
            continue
        dose = float(r["Small Mol Concentration (uM)"])
        if name == "Taxol":
            name = "Paclitaxel"
        plate = r["Assay Plate"]
        hour = float(r["Time Point (hr)"])
        control = float(r["Total Control Cell Count"])
        controls[plate, hour].add(control)
        samples[name, dose, plate][hour, r["Assay Well"]].append(
            (float(r["Total Cell Count After Treatment"]), float(r["Relative Cell Count"]))
        )
    if any(len(v) != 1 for v in controls.values()):
        raise ValueError("No unique control count per plate and clock")
    curves = defaultdict(list)
    for (drug, dose, plate), entries in sorted(samples.items()):
        clocks = sorted({h for h, w in entries})
        wells = sorted({w for h, w in entries})
        values = []
        for h in clocks:
            reps = [np.array(entries[h, w]) for w in wells]
            if any(len(r) == 0 for r in reps):
                raise ValueError("Incomplete physical well series")
            # Each physical well has equal weight even for duplicate exporter rows.
            values.append(
                [
                    mean(float(r[:, 0].mean()) for r in reps),
                    next(iter(controls[plate, h])),
                    mean(float(r[:, 1].mean()) for r in reps),
                    mean(float(r[:, 0].min()) for r in reps),
                    mean(float(r[:, 0].max()) for r in reps),
                ]
            )
        curves[drug, dose].append((plate, np.array(clocks), np.array(values)))
    return curves


def operator_data(folder, operator):
    (path,) = folder.glob(f"Screen2035{'8' if operator=='A' else '9'}_*.xlsx")
    if digest(path) != OPERATORS[operator]:
        raise ValueError("Independent death assay changed")
    b = load_workbook(path, read_only=True, data_only=True)
    plates = defaultdict(list)
    seen = set()
    try:
        it = b["Data"].values
        header = next(it)
        for row in it:
            r = dict(zip(header, row))
            id_ = r["barcode"], r["well"]
            if id_ in seen or r["timepoint"] != 72 or r["role"] != "treatment":
                raise ValueError("Unexpected well, drug exposure or duplicate")
            seen.add(id_)
            l, d = r["cell_count"], r["dead_count"]
            l0, d0 = r["cell_count__time0"], r["dead_count__time0"]
            c, dc = r["cell_count__ctrl"], r["dead_count__ctrl"]
            if d != r["corpse_count"] + r.get("cell_count_dead", r.get("cell_count__dead")) or not np.isclose(
                r["fraction_dead"], d / (d + l)
            ):
                raise ValueError("Independent dead-material partition does not balance")
            kd = death_rate(l0, l, d0, d, 72) - death_rate(l0, c, d0, dc, 72)
            surv = math.log(l / (l + d)) - math.log(c / (c + dc))
            # This difference is the exact contribution of differential viable fraction
            # to the endpoint drug/control log ratio before averaging across wells.
            total = math.log((l + d) / (c + dc))
            live = math.log(l / c)
            if abs(total + surv - live) > 1e-10:
                raise ValueError("Count partition identity failed")
            plates[r["agent"], float(r["concentration"]), id_[0]].append(
                (kd, surv / 72, live / 72, total / 72, d / (l + d), math.log(l / l0) / 72, math.log(c / l0) / 72)
            )
    finally:
        b.close()
    profiles = defaultdict(list)
    for (drug, dose, plate), wells in sorted(plates.items()):
        profiles[drug, dose].append(np.mean(wells, axis=0))
    return {key: np.mean(v, axis=0).tolist() for key, v in profiles.items()}, dict(
        wells=len(seen), plates=len({p for d, c, p in plates})
    )


def paclitaxel_dye(folder):
    path = folder / "41467_2022_34536_MOESM8_ESM.xlsx"
    if digest(path) != DYE_SHA:
        raise ValueError("Dye Drop reference changed")
    b = load_workbook(path, read_only=True, data_only=True)
    groups = defaultdict(list)
    try:
        it = b["Fig 1a"].values
        header = next(it)
        for row in it:
            r = dict(zip(header, row))
            if r["DrugName"] not in ("Paclitaxel", "-"):
                continue
            if (
                r["Time"] != 24
                or r["CellLine"] != "MCF10A-H2B-mCherry"
                or r["NucleiCount"] != r["Cellcount"] + r["DeadCount"]
            ):
                raise ValueError("Dye Drop endpoint or cell identity changed")
            groups[r["ImageType"], r["Barcode"], float(r["Conc"])].append((r["Cellcount"], r["DeadCount"]))
    finally:
        b.close()
    out = defaultdict(lambda: defaultdict(list))
    for (kind, plate, dose), wells in sorted(groups.items()):
        if dose == 0:
            continue
        live, dead = np.mean(wells, axis=0)
        ctrl, cd = np.mean(groups[kind, plate, 0.0], axis=0)
        out[kind][dose].append(
            [
                dead / (live + dead),
                cd / (ctrl + cd),
                np.log((live / (live + dead)) / (ctrl / (ctrl + cd))) / 24,
                np.log(live / ctrl) / 24,
            ]
        )
    return {
        kind: {dose: np.mean(v, axis=0).tolist() for dose, v in groups.items()} for kind, groups in out.items()
    }

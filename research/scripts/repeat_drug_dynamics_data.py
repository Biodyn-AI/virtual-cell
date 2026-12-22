"""Read sealed early imaging data; separate wells, fields, drugs and assay channels."""

import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ALIASES = {
    "erl": "erlotinib",
    "cis": "cisplatin",
    "eto": "etoposide",
    "gem": "gemcitabine",
    "txl": "paclitaxel",
    "dox": "doxorubicin",
    "nvb": "vinorelbine",
}
FIELDS = ("site", "plate", "line", "drug", "dose", "well")


def selected_rows(rows, time_col, cutoff):
    for row in rows:
        try:
            t = float(row[time_col])
        except (ValueError, IndexError):
            continue
        if 0 <= t <= cutoff:
            yield t, row


def phase_label(text):
    if text.strip().lower() == "control":
        return "vehicle", 0.0
    m = re.fullmatch(r"(.+?)\s+([-+.\deE]+)\s*(nM|uM|µM|μM)", text.strip(), re.I)
    if m is None:
        return None
    label = m[1].lower().strip()
    return ALIASES.get(label, label), float(m[2]) * (
        0.001 if m[3].lower() == "nm" else 1.0
    )


def state(entries):
    # Duplicate reads at the same clock are one observation of the same column/well.
    return {
        k: (np.array(sorted(rows)), np.array([np.mean(rows[t]) for t in sorted(rows)]))
        for k, rows in entries.items()
    }


def simple_rows():
    return defaultdict(lambda: defaultdict(list))


def dusseldorf(raw, cutoff):
    import openpyxl

    entries = simple_rows()
    with zipfile.ZipFile(raw / "hhu.zip") as archive:
        protocol = next(
            n
            for n in archive.namelist()
            if "/input/protocols/" in n and n.endswith(".xlsx")
        )
        ws = openpyxl.load_workbook(
            io.BytesIO(archive.read(protocol)), read_only=True, data_only=True
        )
        it = iter(ws.active.values)
        keys = [str(c).replace("\n", " ") for c in next(it)]
        lookup = {}
        for fields in it:
            row = dict(zip(keys, fields))
            drug = row["Fluid name"]
            plate_well = str(row["Dispensed well"])
            if not re.fullmatch(r"[A-P]\d+", plate_well):
                continue
            well = plate_well[0] + str(int(plate_well[1:]))
            if drug == "DMSO normalization":
                lookup.setdefault(well, ("vehicle", 0.0))
            elif re.fullmatch(r"Drug\d+", str(drug)) and row["Units"] == "µM":
                if (
                    well in lookup
                    and lookup[well][0] != "vehicle"
                    and lookup[well] != (drug, row["Dispensed concentration"])
                ):
                    raise ValueError(f"Nonunique drug identity at {well}")
                lookup[well] = (drug, float(row["Dispensed concentration"]))
        ws.close()
        for name in sorted(archive.namelist()):
            if "/input/data/" not in name or not name.endswith(".txt"):
                continue
            line = Path(name).name.split("_")[0]
            rows = csv.reader(
                archive.read(name).decode("utf-8-sig").splitlines(), delimiter="\t"
            )
            header = next(row for row in rows if "Elapsed" in row)
            columns = [
                (j, well, lookup[well])
                for j, well in enumerate(header)
                if well in lookup
            ]
            for t, row in selected_rows(rows, header.index("Elapsed"), cutoff):
                for j, well, (drug, dose) in columns:
                    entries[("Düsseldorf", line, line, drug, dose, well)][t].append(
                        float(row[j])
                    )
    return state(entries)


def boston(raw, cutoff):
    curves = {}
    for filename, tag in [
        ("lahav_dose.csv", "dose"),
        ("lahav_replicates.csv", "repeat"),
    ]:
        values = simple_rows()
        seen = set()
        with (raw / filename).open() as f:
            rows = csv.reader(f)
            header = next(rows)
            idx = {k: header.index(k) for k in header}
            for t, r in selected_rows(rows, idx["Elapsed"], cutoff):
                dose = float(r[idx["concentration"]])
                well = r[idx["well"]]
                seed = r[idx["seed"]]
                field = (t, well, r[idx["img"]])
                if field in seen:
                    raise ValueError("Duplicated Boston image field")
                seen.add(field)
                for channel, col in [
                    ("objects", "tot_cells"),
                    ("live", "intersect_live_cells"),
                ]:
                    key = (
                        "Boston " + tag + " " + channel,
                        tag,
                        seed,
                        "cisplatin" if dose else "vehicle",
                        dose,
                        well,
                    )
                    values[key][t].append(float(r[idx[col]]))
        # Sum the three distinct fields from each physical Boston well and time.
        for k, r in values.items():
            times = sorted(t for t, x in r.items() if len(x) == 3)
            if times:
                curves[k] = np.array(times), np.array([sum(r[t]) for t in times])
    return curves


def meyer(raw, cutoff):
    entries = simple_rows()
    claimed = set()
    with tarfile.open(raw / "meyer.tgz") as archive:
        for member in sorted(archive.getmembers(), key=lambda m: m.name):
            basename = Path(member.name).name
            if "/data/singles/" not in member.name or not basename.endswith(
                "phase.csv"
            ):
                continue
            # Reprocessing of the same 3 March 2017 experiment; keep the explicit-unit original.
            if basename.startswith(("030317-2", "030317-2-R1")):
                continue
            date, line = basename.split("_")[:2]
            plate = date
            content = archive.extractfile(member).read()
            try:
                s = content.decode("utf-8-sig")
            except UnicodeDecodeError:
                s = content.decode("cp1252")
            rows = csv.reader(s.splitlines())
            hdr = next(r for r in rows if "Elapsed" in r)
            cols = []
            for j, h in enumerate(hdr):
                label = phase_label(h.replace("Â", ""))
                if not label:
                    continue
                drug, dose = label
                group = (plate, line, drug, dose)
                if group in claimed:
                    continue
                if any(c[1:3] == (drug, dose) for c in cols):
                    continue
                cols.append((j, drug, dose))
            for j, drug, dose in cols:
                claimed.add((plate, line, drug, dose))
            for t, r in selected_rows(rows, hdr.index("Elapsed"), cutoff):
                for j, drug, dose in cols:
                    if j < len(r) and r[j].strip():
                        key = ("Meyer", plate, line, drug, dose, f"export-{j}")
                        entries[key][t].append(float(r[j]))
    return state(entries)


def interpolate_prefix(times, counts, cutoff, offset):
    valid = (times <= cutoff) & np.isfinite(counts) & (counts >= 0)
    t, y = times[valid], counts[valid]
    if len(t) < 3 or t[0] > 8 or cutoff - t[-1] > 8 or t[-1] - t[0] < cutoff * 0.65:
        return None
    # Carry the last available value to the issue time if the historical clock is irregular.
    return np.log2(offset + np.interp(np.linspace(0, cutoff, 9), t, y))


def bank(curves, cutoff):
    rows = []
    for k, (t, y) in sorted(curves.items()):
        offset = 0.1 if k[0] == "Meyer" else 1.0
        x = interpolate_prefix(t, y, cutoff, offset)
        if x is not None:
            rows.append((k, x))
    return {
        **{f: np.array([k[i] for k, _ in rows]) for i, f in enumerate(FIELDS)},
        "prefix": np.stack([x for _, x in rows]),
        "cutoff": cutoff,
    }


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def external(root, cutoff):
    raw = root / "source"
    if cutoff > 24:
        previous = 24 if cutoff == 48 else 48
        receipt = root / f"issue_{previous}_seal.json"
        if not receipt.exists():
            raise ValueError(
                f"Previous {previous}h numeric forecasts must already be sealed"
            )
        hashes = json.loads(receipt.read_text())["parts"]
        if any(file_sha(root / k) != h for k, h in hashes.items()):
            raise ValueError("Earlier numeric issue changed")
    curves = boston(raw, cutoff)
    if cutoff != 64:
        curves.update(dusseldorf(raw, cutoff))
        curves.update(meyer(raw, cutoff))
    out = bank(curves, cutoff)
    np.savez_compressed(root / f"prefix_{cutoff}.npz", **out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("clock", type=int, choices=[24, 48, 64])
    o = p.parse_args()
    external(o.folder, o.clock)

"""Project native individual MDA-MB-231 dry masses from the Utah phase-imaging screen."""

import argparse
import csv
import itertools
import json
import re
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import h5py
import numpy as np
from repeat_dry_mass_source import EARLY_FIELDS, digest, write_csv

CLOCKS = (0, 0.5, 1, 1.5, 2)
# Original image timestamps first pass through MATLAB double-precision day
# numbers. Allow only 36 microseconds for subtraction of these day numbers.
CLOCK_EPS = 1e-8
UTAH_FIELDS = [*EARLY_FIELDS, "background", "native_track", "native_location"]


def closest_native(times, hours):
    """Select a unique native detection per clock and resolve a tie toward the earlier time."""
    choices = []
    for requested in hours:
        after = np.searchsorted(times, requested)
        allowed = [i for i in (after - 1, after) if 0 <= i < len(times)]
        if not allowed:
            return None
        distance = min(abs(times[i] - requested) for i in allowed)
        if distance > 1 / 6 + CLOCK_EPS:
            return None
        idx = min(
            i for i in allowed if abs(times[i] - requested) <= distance + CLOCK_EPS
        )
        if (idx and times[idx] == times[idx - 1]) or (
            idx + 1 < len(times) and times[idx] == times[idx + 1]
        ):
            return None
        choices.append(idx)
    return choices if len(set(choices)) == len(choices) else None


def named_well(location):
    if not 1 <= location <= 864:
        raise ValueError(f"Unknown Utah physical position {location}")
    plate_order, pos = divmod(location - 1, 9)
    col, vertical = divmod(plate_order, 8)
    row = 7 - vertical if col % 2 else vertical
    well = f"{chr(ord('A') + row)}{col + 1}"
    return well, f"{well}/position_{pos + 1}"


def control_background(panel, drug_id):
    return {
        ("A", 1): "ethanol",
        ("B", 1): "untreated",
        ("A", 2): "DMSO",
        ("B", 2): "DMSO",
    }[panel, drug_id]


def text_var(handle, key):
    return "".join(chr(int(v)) for v in handle[key][:].ravel())


def acquisition(path):
    panel = re.search(r"_Panel([AB])_([123])\.mat$", path.name)
    if panel is None or "MDAMB231" not in path.name:
        raise ValueError(
            f"Individual-cell intake requires a native MDA-MB-231 file {path}"
        )
    with h5py.File(path) as handle:
        # MATLAB day 367 is Python ordinal 1. This is the actual image clock.
        physical_date = date.fromordinal(int(handle["time0"][0, 0])) - timedelta(
            days=366
        )
        folder = text_var(handle, "froot")
        label = text_var(handle, "fstart")
        digits = physical_date.strftime("%m%d%y")
        if digits not in folder and digits not in label:
            raise ValueError(
                f"Actual imaging time and source acquisition path disagree {path.name} {physical_date} {label}"
            )
        headers = [
            text_var(handle, ref) for ref in handle["tracksColHeaders"][:].ravel()
        ]
        if any(
            s not in headers[i].lower()
            for i, s in [
                (2, "mass"),
                (3, "time"),
                (4, "id"),
                (7, "loc"),
                (8, "frame"),
                (10, "drug"),
            ]
        ):
            raise ValueError(f"Unexpected native tracking-table headers {headers}")
        size = handle["tracks"].shape
        if size[0] != len(headers):
            raise ValueError(f"Tracking column count changed {size}")
        return {
            "source_file": path.name,
            "date": physical_date.isoformat(),
            "panel": panel[1],
            "run": int(panel[2]),
            "source_clock_label": label,
            "native_rows": int(size[1]),
            "headers": headers,
            "source_md5": "",
        }


def control_metadata(table):
    """Read only position, ID, time, frame and condition to find the native target identities."""
    blocks = []
    for start in range(0, table.shape[1], 100_000):
        stop = min(start + 100_000, table.shape[1])
        drug = table[10, start:stop]
        control = np.isin(drug, [1, 2])
        if not control.any():
            continue
        rows = np.flatnonzero(control)
        blocks.append(
            np.column_stack(
                [
                    rows + start,
                    *(table[i, start:stop][rows] for i in [3, 4, 7, 8]),
                    drug[rows],
                ]
            )
        )
    if not blocks:
        raise ValueError("No direct drug-free observations")
    meta = np.concatenate(blocks)
    # Some archived location exports include a dummy zero-ID object. These
    # entries have no physical frame or tracking identity.
    meta = meta[(meta[:, 2] > 0) & (meta[:, 4] > 0) & np.isfinite(meta[:, 1])]
    return meta[np.lexsort((meta[:, 1], meta[:, 2], meta[:, 3]))]


def collect_ids(meta, info, calibration):
    starts = np.r_[
        0,
        1 + np.flatnonzero(np.any(meta[1:, 2:4] != meta[:-1, 2:4], axis=1)),
        len(meta),
    ]
    planned = []
    for begin, end in itertools.pairwise(starts):
        if end - begin < 5:
            continue
        raw = meta[begin:end]
        clock = raw[:, 1] - raw[0, 1]
        early = closest_native(clock, CLOCKS)
        if early is None:
            continue
        physical_id = int(raw[0, 2])
        loc = int(raw[0, 3])
        drug_id = int(raw[0, 5])
        if np.any(raw[early, 5] != drug_id):
            raise ValueError(
                "Native cell control changes within its first five measurements"
            )
        well, field = named_well(loc)
        acquisition_id = f"Utah/{info['date']}/panel_{info['panel']}/run_{info['run']}"
        track_id = f"{acquisition_id}/{field}/{physical_id}"
        row = {
            "track_id": track_id,
            "site": "Utah",
            "line": "MDA-MB-231",
            "acquisition": acquisition_id,
            "date": info["date"],
            "well": well,
            "field": field,
            "lineage": f"{field}/track_{physical_id}",
            "arm": "untreated",
            "drug": "none",
            "dose_uM": 0,
            "panel": f"panel_{info['panel']}",
            "role": "calibration" if calibration else "test",
            "origin_frame": int(raw[0, 4]),
            "background": control_background(info["panel"], drug_id),
            "native_track": physical_id,
            "native_location": loc,
        }
        for k, idx in enumerate(early):
            row[f"time{k}"] = float(clock[idx])
        future = closest_native(clock, [4.0]) if calibration else None
        planned.append(
            (
                row,
                raw[early, 0].astype(int).tolist(),
                int(raw[future[0], 0]) if future is not None else None,
            )
        )
    return planned


def read_selected_mass(table, indices):
    """Use HDF5 point selections so no neighboring held late values enter memory."""
    ordered = np.asarray(sorted(set(indices)), dtype="int64")
    masses = {}
    for start in range(0, len(ordered), 300):
        segment = ordered[start : start + 300]
        values = table[2, segment]
        masses.update(zip(segment.tolist(), values.tolist()))
    return masses


def extract_panel(source, path, output):
    """Checkpoint one original plate against the prospectively registered physical clock."""
    frozen = json.loads(
        (source / "source_metadata/Utah2022_physical_registration.json").read_text()
    )
    registered = next(r for r in frozen["sources"] if r["file"] == path.name)
    info = acquisition(path)
    if (
        info["date"] != registered["date"]
        or list(info["headers"]) != registered["headers"]
    ):
        raise ValueError(f"Original physical registration changed for {path.name}")
    info["source_md5"] = registered["official_md5"]
    info["role"] = (
        "calibration" if info["date"] == frozen["calibration_date"] else "test"
    )
    panel_out = output / "plates" / path.stem
    panel_out.mkdir(parents=True, exist_ok=True)
    records, calibration = [], []
    with h5py.File(path) as handle:
        table = handle["tracks"]
        meta = control_metadata(table)
        planned = collect_ids(meta, info, info["role"] == "calibration")
        requested = [
            idx
            for _, early, late in planned
            for idx in (early + ([late] if late is not None else []))
        ]
        masses = read_selected_mass(table, requested)
        for row, early, late in planned:
            values = [masses[idx] for idx in early]
            if not all(np.isfinite(v) and v > 0 for v in values):
                continue
            row.update({f"mass{i}": value for i, value in enumerate(values)})
            records.append(row)
            if late is not None and np.isfinite(masses[late]) and masses[late] > 0:
                calibration.append(
                    {"track_id": row["track_id"], "mass_at_4h": masses[late]}
                )
    write_csv(panel_out / "early.csv", UTAH_FIELDS, records)
    write_csv(panel_out / "calibration.csv", ["track_id", "mass_at_4h"], calibration)
    info.update(
        eligible=len(records),
        labeled_calibration=len(calibration),
        early_sha256=digest(panel_out / "early.csv"),
        calibration_sha256=digest(panel_out / "calibration.csv"),
    )
    (panel_out / "receipt.json").write_text(json.dumps(info, indent=2) + "\n")


def extract(source, output):
    frozen = json.loads(
        (source / "source_metadata/Utah2022_physical_registration.json").read_text()
    )
    experiments = frozen["sources"]
    if len(experiments) != 6 or len({r["date"] for r in experiments}) != 6:
        raise ValueError("Expected six distinct Utah MDA-MB-231 physical acquisitions")
    all_rows, calibration, completed = [], [], []
    for experiment in experiments:
        path = source / "source_sealed/Utah2022" / experiment["file"]
        panel_out = output / "plates" / path.stem
        if not (panel_out / "receipt.json").exists():
            extract_panel(source, path, output)
        rec = json.loads((panel_out / "receipt.json").read_text())
        if (
            rec["source_md5"] != experiment["official_md5"]
            or rec["date"] != experiment["date"]
        ):
            raise ValueError("Plate does not match independent source registration")
        completed.append(rec)
        for name, target in [("early", all_rows), ("calibration", calibration)]:
            if digest(panel_out / f"{name}.csv") != rec[f"{name}_sha256"]:
                raise ValueError(
                    f"Changed intermediate observations {path.name} {name}"
                )
            with (panel_out / f"{name}.csv").open() as stream:
                target.extend(csv.DictReader(stream))
    all_rows.sort(key=lambda r: r["track_id"])
    if len({x["track_id"] for x in all_rows}) != len(all_rows):
        raise ValueError("An original Utah cell was included twice")
    write_csv(output / "early.csv", UTAH_FIELDS, all_rows)
    write_csv(
        output / "calibration.csv",
        ["track_id", "mass_at_4h"],
        sorted(calibration, key=lambda r: r["track_id"]),
    )
    counts = Counter((r["role"], r["background"]) for r in all_rows)
    registry = {
        "source": "10.6084/m9.figshare.16840435.v1",
        "calibration_date": frozen["calibration_date"],
        "enrolled": {"/".join(k): v for k, v in sorted(counts.items())},
        "physical_recordings": completed,
        "calibration_outcomes": len(calibration),
        "early_sha256": digest(output / "early.csv"),
        "calibration_sha256": digest(output / "calibration.csv"),
    }
    (output / "source_registry.json").write_text(json.dumps(registry, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plate", type=Path)
    args = parser.parse_args()
    if args.plate:
        extract_panel(args.source, args.plate, args.output)
    else:
        extract(args.source, args.output)

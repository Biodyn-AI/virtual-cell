"""Project admissible nuclear reporter records from the registered Penn control wells."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_score import immutable
from repeat_erk_pulse_events import event_table
from repeat_erk_pulse_source import decision_clocks, digest, phase_minutes


def field_design(control, first):
    seconds = np.asarray(control["pulse_seconds"], dtype=float)
    if (
        control["seconds_per_frame"] != 60
        or not np.isfinite(seconds).all()
        or np.any(seconds % 60 != 0)
    ):
        raise ValueError("The native pulse clock is not on the registered minute grid")
    pulses = (seconds / 60).astype(int).tolist()
    return {
        "site": "Penn",
        "acquisition": control["date"],
        "cell_line": control["cell_line"],
        "pulses": pulses,
        "levels": [control["level"]] * len(pulses),
        "events": decision_clocks(pulses, first),
    }


def native_rows(path, allowed):
    first = np.inf
    pieces = []
    raw_names = ["time_in_seconds", "track_id", "nuc_ERKKTR_intensity_mean"]
    for raw in pd.read_csv(path, usecols=raw_names, dtype=str, chunksize=120000):
        seconds = pd.to_numeric(raw.time_in_seconds, errors="raise")
        if not np.isfinite(seconds).all() or (seconds % 60 != 0).any():
            raise ValueError("Unexpected native acquisition clock")
        minutes = (seconds / 60).astype(int)
        first = min(first, minutes.min())
        keep = minutes.isin(allowed)
        # Interpret fluorescence only after imposing the registered acquisition clocks.
        pieces.append(
            pd.DataFrame(
                {
                    "minute": minutes[keep],
                    "track": pd.to_numeric(raw.track_id[keep]),
                    "nucleus": pd.to_numeric(
                        raw.nuc_ERKKTR_intensity_mean[keep], errors="raise"
                    ),
                }
            )
        )
    if not np.isfinite(first):
        raise ValueError("Empty acquisition")
    frame = pd.concat(pieces, ignore_index=True)
    unidentified = frame.track.isna() | (frame.track < 0)
    frame = frame.loc[~unidentified].copy()
    if (frame.track % 1 != 0).any():
        raise ValueError("Original track identifier is nonintegral")
    frame["track"] = frame.track.astype(int)
    ambiguous = frame.duplicated(["track", "minute"], keep=False)
    return (
        frame.loc[~ambiguous],
        int(first),
        {
            "ambiguous_rows": int(ambiguous.sum()),
            "untracked_rows": int(unidentified.sum()),
        },
    )


def first_minute(path):
    earliest = np.inf
    for part in pd.read_csv(path, usecols=["time_in_seconds"], chunksize=180000):
        earliest = min(earliest, part.time_in_seconds.min())
    if not np.isfinite(earliest) or earliest % 60:
        raise ValueError("Invalid first native clock")
    return int(earliest // 60)


def enroll(parent, root):
    original = json.loads((root / "repro/original_control_registry.json").read_text())
    if len(original) != 12 or len({v["date"] for v in original.values()}) != 6:
        raise ValueError(
            "All six dates and twelve required physical wells must be enrolled"
        )
    fields, events, sources = {}, {}, {}
    register = json.loads((parent / "fields/early_registry.json").read_text())
    historical = json.loads((parent / "events/registry.json").read_text())
    dest = root / "events/primary"
    dest.mkdir(parents=True, exist_ok=True)
    for field in sorted(historical):
        state = historical[field]["primary"]
        if "sha256" not in state:
            continue
        src = parent / "events/primary" / (field + ".csv.gz")
        if digest(src) != state["sha256"]:
            raise ValueError("An original calibration source changed")
        raw = pd.read_csv(src, float_precision="round_trip")
        calibration = raw[raw.role == "calibration"]
        if calibration.empty:
            continue
        path = dest / src.name
        calibration.to_csv(
            path, index=False, compression={"method": "gzip", "mtime": 0}
        )
        folder = root / "fields" / field
        folder.mkdir(parents=True, exist_ok=True)
        record = parent / "fields" / field / "source_registry.json"
        if digest(record) != register[field]:
            raise ValueError("Original physical schedule changed")
        shutil.copyfile(record, folder / record.name)
        fields[field] = register[field]
        events[field] = {
            "primary": {
                "calibration": len(calibration),
                "held": 0,
                "sha256": digest(path),
            }
        }
    for field, info in sorted(original.items()):
        src = root / "original" / (field + ".csv.gz")
        receipt = json.loads(src.with_suffix(".gz.receipt.json").read_text())
        if (
            digest(src) != receipt["sha256"]
            or receipt["crc"] != info["CRC"]
            or receipt["member"] != info["name"]
        ):
            raise ValueError("Different official untreated sample")
        start = first_minute(src)
        design = field_design(info, start)
        allowed = phase_minutes(design["events"], "early")
        rows, first, audit = native_rows(src, allowed)
        if first != start:
            raise ValueError("Inconsistent original observation start")
        folder = root / "fields" / field
        folder.mkdir(parents=True, exist_ok=True)
        early = folder / "early.csv.gz"
        rows.to_csv(early, index=False, compression={"method": "gzip", "mtime": 0})
        record = folder / "source_registry.json"
        immutable(
            record,
            {
                "field": design,
                "early_sha256": digest(early),
                "original_sha256": receipt["sha256"],
                "first": first,
                "audit": audit,
            },
        )
        table = event_table(rows, design, field)
        if (
            table.empty
            or table.id.duplicated().any()
            or table.loc[table.role == "held", "response"].notna().any()
        ):
            raise ValueError("Empty, ambiguous or unmasked physical roster")
        output = dest / (field + ".csv.gz")
        table.to_csv(output, index=False, compression={"method": "gzip", "mtime": 0})
        fields[field] = digest(record)
        events[field] = {
            "primary": {**table.role.value_counts().to_dict(), "sha256": digest(output)}
        }
        sources[field] = {
            **receipt,
            "audit": audit,
            "cell_line": info["cell_line"],
            "date": info["date"],
        }
        print(field, events[field]["primary"], flush=True)
    immutable(root / "fields/early_registry.json", fields)
    immutable(root / "events/registry.json", events)
    immutable(
        root / "source_physical.json",
        {
            "original_calibration_sha256": digest(parent / "events/registry.json"),
            "Penn": sources,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    enroll(args.parent, args.root)

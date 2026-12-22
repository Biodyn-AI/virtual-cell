"""Reconstruct the Penn forecast inputs from their native seconds and optical measurements."""

import argparse
import csv
import gzip
import hashlib
import inspect
import io
import json
import math
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from repeat_dry_mass_score import immutable
from repeat_erk_physical_replay import verify_forecast_field
from repeat_erk_physical_replay_run import invoke, masked_rows
from repeat_erk_pulse_source import digest


def physical_events(pulse_seconds):
    seconds = list(pulse_seconds)
    if seconds != sorted(set(seconds)) or any(s % 60 for s in seconds):
        raise ValueError("Invalid native pulse clocks")
    selected = []
    for i in range(len(seconds) * 2 // 5, len(seconds)):
        if i == 0 or seconds[i] - seconds[i - 1] < 1200:
            continue
        if i + 1 < len(seconds) and seconds[i + 1] - seconds[i] <= 600:
            continue
        selected.append(int(seconds[i] // 60))
    return selected


def pre_pulse_records(rows, events):
    allowed = {60 * (t + lag) for t in events for lag in (-6, -4, -2)}
    if allowed & {60 * (t + 10) for t in events}:
        raise ValueError("Receiving outcomes overlap input clocks")
    clocks = defaultdict(dict)
    repeated = set()
    for row in rows:
        second = float(row["time_in_seconds"])
        if second not in allowed:
            continue
        track = float(row["track_id"] or "nan")
        if not math.isfinite(track) or track < 0:
            continue
        if not track.is_integer():
            raise ValueError("Nonintegral native track")
        minute, track = int(second // 60), int(track)
        if track in clocks[minute]:
            repeated.add((minute, track))
        clocks[minute][track] = float(row["nuc_ERKKTR_intensity_mean"] or "nan")
    for minute, track in repeated:
        del clocks[minute][track]
    return clocks


def worker():
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|*") as archive:
        members = {item.name: archive.extractfile(item).read() for item in archive}
    spec = json.loads(members["spec.json"])
    events = physical_events(spec["seconds"])
    if events != spec["registered_events"]:
        raise ValueError("Native schedule differs from the event projection")

    def rows(name):
        return csv.DictReader(io.StringIO(members[name].decode()))

    clocks = pre_pulse_records(rows("native.csv"), events)
    report = verify_forecast_field(events, clocks, list(rows("issued.csv")), 0)
    print(json.dumps({**report, "physical_pulses": len(events)}, allow_nan=False))


def run(root, host):
    controls = json.loads((root / "repro/original_control_registry.json").read_text())
    native = json.loads((root / "source_physical.json").read_text())["Penn"]
    roster = json.loads((root / "events/registry.json").read_text())
    if set(controls) != set(native) or len(controls) != 12:
        raise ValueError("Expected the twelve original untreated wells")
    field_hashes = json.loads((root / "fields/early_registry.json").read_text())
    dest = root / "repro/independent_inputs"
    dest.mkdir(exist_ok=True)
    # Send the reviewed numerical functions and pre-pulse source columns to Linux.
    code = "import csv, io, json, math, sys, tarfile\nfrom collections import defaultdict\nimport numpy as np\n"
    code += "\n".join(
        inspect.getsource(f)
        for f in (physical_events, pre_pulse_records, verify_forecast_field, worker)
    )
    code += "\nworker()\n"
    reports = {}
    for field in sorted(controls):
        record = root / "fields" / field / "source_registry.json"
        original = root / "original" / (field + ".csv.gz")
        query = root / "events/primary" / (field + ".csv.gz")
        binding = {
            "reader": hashlib.sha256(code.encode()).hexdigest(),
            "experiment": controls[field]["name"],
            "source": digest(original),
            "query": digest(query),
            "registry": digest(record),
        }
        if (
            binding["source"] != native[field]["sha256"]
            or binding["query"] != roster[field]["primary"]["sha256"]
            or binding["registry"] != field_hashes[field]
            or binding["experiment"] != native[field]["member"]
        ):
            raise ValueError("Changed original field or forecast")
        file = dest / (field + ".json")
        if file.exists():
            previous = json.loads(file.read_text())
            if previous["binding"] != binding:
                raise ValueError("Physical review inputs changed")
            reports[field] = previous["validation"]
            continue
        events = json.loads(record.read_text())["field"]["events"]["held"]
        seconds = controls[field]["pulse_seconds"]
        if physical_events(seconds) != events:
            raise ValueError("Different receiving events")
        wanted = {60 * (t + delta) for t in events for delta in (-6, -4, -2)}
        columns = ["time_in_seconds", "track_id", "nuc_ERKKTR_intensity_mean"]
        with gzip.open(original, "rb") as stream:
            raw = masked_rows(stream, columns, wanted, 1)
        keep = ["role", "minute", "track", "pre_6", "pre_4", "pre_2", "baseline"]
        issued = pd.read_csv(query, usecols=keep, dtype=str, keep_default_na=False)
        saved = issued.loc[issued.role == "held", keep[1:]].to_csv(index=False).encode()
        files = {
            "spec.json": json.dumps(
                {"seconds": seconds, "registered_events": events}
            ).encode(),
            "native.csv": raw,
            "issued.csv": saved,
        }
        verified = invoke(files, code, host)
        immutable(file, {"binding": binding, "validation": verified})
        reports[field] = verified
        print(field, verified, flush=True)
    sums = {
        k: sum(r[k] for r in reports.values())
        for k in ("decisions", "baseline_values", "physical_pulses")
    }
    immutable(
        root / "repro/physical_input_review.json",
        {
            "fields": reports,
            "totals": sums,
            "max_abs_difference": max(
                r["max_abs_difference"] for r in reports.values()
            ),
            "acquisition_dates": sorted({v["date"] for v in native.values()}),
            "host": host,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--host", default="ihor1")
    args = cli.parse_args()
    run(args.root, args.host)

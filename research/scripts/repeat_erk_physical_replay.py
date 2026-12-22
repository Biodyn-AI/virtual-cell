"""Reconstruct the physical ERK input roster from recorded frames without the issuing reader."""

import csv
import io
import json
import math
import sys
import tarfile
from collections import Counter, defaultdict

import numpy as np


def curie_frame(tracks, spots):
    # The publisher rounds segmented-object positions upwards. Enumerate the
    # nearby integer pixels and reject every ambiguous bipartite match.
    positions = defaultdict(list)
    for i, (x, y, _) in enumerate(spots):
        if math.isfinite(x) and math.isfinite(y):
            positions[math.ceil(x), math.ceil(y)].append(i)
    id_counts = Counter(t for t, _, _ in tracks)
    edges = defaultdict(list)
    degree = Counter()
    for i, (track, x, y) in enumerate(tracks):
        if not (
            math.isfinite(track) and track > 0 and math.isfinite(x) and math.isfinite(y)
        ):
            continue
        for sx in range(math.floor(x) - 1, math.floor(x) + 3):
            for sy in range(math.floor(y) - 1, math.floor(y) + 3):
                if (sx - x) ** 2 + (sy - y) ** 2 < 2:
                    for j in positions.get((sx, sy), ()):
                        edges[i].append(j)
                        degree[j] += 1
    return {
        int(tracks[i][0]): spots[js[0]][2]
        for i, js in edges.items()
        if len(js) == 1 and degree[js[0]] == 1 and id_counts[tracks[i][0]] == 1
    }


def verify_forecast_field(events, clocks, issued, shift):
    saved = {(int(r["minute"]), int(r["track"])): r for r in issued}
    physical = set()
    compared = 0
    worst = 0.0
    for event in events:
        earlier = [clocks.get(event + shift + delta, {}) for delta in (-6, -4, -2)]
        tracks = set.intersection(*(set(f) for f in earlier))
        for track in tracks:
            values = [f[track] for f in earlier]
            if not all(math.isfinite(x) and x > 0 for x in values):
                continue
            key = event, track
            physical.add(key)
            if key not in saved:
                raise ValueError(f"Original input roster is missing {key}")
            row = saved[key]
            expected = np.array([*values, np.median(values)])
            difference = np.abs(
                expected
                - [float(row[n]) for n in ("pre_6", "pre_4", "pre_2", "baseline")]
            )
            if not np.all(difference <= 1e-10 * np.maximum(1, np.abs(expected))):
                raise ValueError(f"Original fluorescence differs at {key}")
            worst = max(worst, float(np.max(difference)))
            compared += 4
    if len(issued) != len(saved) or set(saved) != physical:
        raise ValueError("Physical and forecast roster differs")
    return {
        "decisions": len(physical),
        "baseline_values": compared,
        "max_abs_difference": worst,
    }


def run():
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|*") as archive:
        members = {m.name: archive.extractfile(m).read() for m in archive}
    spec = json.loads(members["spec.json"])

    def read(name):
        return csv.DictReader(io.StringIO(members[name].decode()))

    def number(row, field):
        value = row[field].strip()
        return float(value) if value else float("nan")

    clocks = defaultdict(dict)
    if "bern.csv" in members:
        for row in read("bern.csv"):
            minute, track = int(float(row["time_in_minutes"])), int(
                float(row["track_id"])
            )
            if track in clocks[minute]:
                raise ValueError("Duplicate original track at one time")
            clocks[minute][track] = number(row, "nuc_ERKKTR_intensity_mean")
    else:
        tracked, segmented = defaultdict(list), defaultdict(list)
        for row in read("tracks.csv"):
            tracked[2 * int(float(row["frame"]))].append(
                tuple(
                    number(row, n)
                    for n in ("trackId", "Object_Center_0", "Object_Center_1")
                )
            )
        for row in read("objects.csv"):
            segmented[2 * int(float(row["timestep"]))].append(
                tuple(
                    number(row, n)
                    for n in (
                        "Center of the object_0",
                        "Center of the object_1",
                        "Mean Intensity",
                    )
                )
            )
        for minute, field in tracked.items():
            clocks[minute] = curie_frame(field, segmented[minute])
    answer = {
        name: verify_forecast_field(
            spec["events"], clocks, list(read(name + ".csv")), shift
        )
        for name, shift in spec["shifts"].items()
    }
    print(json.dumps(answer, allow_nan=False))


if __name__ == "__main__":
    run()

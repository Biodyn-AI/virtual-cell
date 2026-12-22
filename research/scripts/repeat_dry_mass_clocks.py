"""Publish original acquisition clocks for comparisons that use only already-observed peers."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from repeat_dry_mass_source import digest, write_csv

FIELDS = [
    "track_id",
    "site",
    "acquisition",
    "date",
    "well",
    "field",
    "first_frame",
    "final_early_frame",
    "first_hours",
    "final_early_hours",
    "clock_source",
]


def clock_row(row, first_frame, last_frame, first_hour, last_hour, clock_source):
    if (
        last_frame <= first_frame
        or last_hour <= first_hour
        or abs((last_hour - first_hour) - float(row["time4"])) > 1e-8
    ):
        raise ValueError(
            f"Native acquisition time differs from the frozen source prefix {row['track_id']}"
        )
    return {
        **{k: row[k] for k in FIELDS[:6]},
        "first_frame": first_frame,
        "final_early_frame": last_frame,
        "first_hours": first_hour,
        "final_early_hours": last_hour,
        "clock_source": clock_source,
    }


def york(root):
    source = root / "York"
    with (source / "early.csv").open() as stream:
        clocks = []
        for row in csv.DictReader(stream):
            origin = int(row["origin_frame"])
            clocks.append(
                clock_row(
                    row,
                    origin,
                    origin + 20,
                    (origin - 1) / 10,
                    (origin + 19) / 10,
                    "source_nominal_six_minute_field_clock",
                )
            )
    write_csv(source / "native_clocks.csv", FIELDS, clocks)
    return {"tracks": len(clocks), "sha256": digest(source / "native_clocks.csv")}


def utah_clock_map(handle):
    # These are original image clocks, stored once per field and camera frame
    # by the authors. They are independent of every measured mass.
    loc = np.asarray(handle["Loc_stored"]).ravel().astype(int)
    frame = np.asarray(handle["ii_stored"]).ravel().astype(int)
    times = np.asarray(handle["t_stored"]).ravel()
    if not (len(loc) == len(frame) == len(times)):
        raise ValueError("Original physical Utah clock arrays have different lengths")
    mapping = {}
    for physical in np.unique(loc):
        valid = (loc == physical) & (frame > 0) & np.isfinite(times)
        frames = frame[valid]
        t = times[valid]
        order = np.argsort(frames)
        frames, t = frames[order], t[order]
        if len(set(frames)) != len(frames):
            raise ValueError("Repeated original camera frame in Utah physical field")
        mapping[physical] = (frames, t, dict(zip(frames.tolist(), t.tolist())))
    return mapping


def utah_plate(root, plate):
    out = root / "Utah/plates" / plate.stem
    with h5py.File(plate) as handle:
        by_location = utah_clock_map(handle)
    with (out / "early.csv").open() as stream:
        clocks = []
        for row in csv.DictReader(stream):
            loc = int(row["native_location"])
            origin = int(row["origin_frame"])
            frames, t, by_frame = by_location[loc]
            first = by_frame[origin]
            decision = first + float(row["time4"])
            possible = np.flatnonzero(abs(t - decision) <= 1e-8)
            if len(possible) != 1:
                raise ValueError(
                    f"Recorded field clock cannot identify the fifth frame {row['track_id']}"
                )
            i = int(possible[0])
            clocks.append(
                clock_row(
                    row,
                    origin,
                    int(frames[i]),
                    first,
                    float(t[i]),
                    "original_plate_image_clock_hours",
                )
            )
    write_csv(out / "native_clocks.csv", FIELDS, clocks)
    return {"tracks": len(clocks), "sha256": digest(out / "native_clocks.csv")}


def join_utah(root):
    dest = root / "Utah"
    frozen = json.loads((dest / "source_registry.json").read_text())
    all_rows = []
    for plate in frozen["physical_recordings"]:
        with (
            dest / "plates" / Path(plate["source_file"]).stem / "native_clocks.csv"
        ).open() as stream:
            all_rows.extend(csv.DictReader(stream))
    all_rows.sort(key=lambda r: r["track_id"])
    with (dest / "early.csv").open() as stream:
        ids = [r["track_id"] for r in csv.DictReader(stream)]
    if [r["track_id"] for r in all_rows] != ids:
        raise ValueError("Utah acquisition clocks and frozen physical roster disagree")
    write_csv(dest / "native_clocks.csv", FIELDS, all_rows)
    return {"tracks": len(all_rows), "sha256": digest(dest / "native_clocks.csv")}


def summarize_times(fields):
    spans = [max(times) - min(times) for times in fields.values()]
    pairs = future = 0
    for times in fields.values():
        sizes = np.unique(times, return_counts=True)[1]
        pairs += len(times) * (len(times) - 1)
        # Every pair with two unequal decision times has exactly one ordering
        # that uses a future peer. Equal-time peers were already observable.
        future += int((len(times) ** 2 - (sizes**2).sum()) // 2)
    return {
        "fields": len(fields),
        "tracks": sum(map(len, fields.values())),
        "field_span_hours_percentiles": dict(
            zip(
                ["min", "p25", "median", "p75", "max"],
                np.percentile(spans, [0, 25, 50, 75, 100]),
            )
        ),
        "ordered_distinct_within_field_pairs": pairs,
        "pairs_with_strictly_future_peer": future,
        "future_peer_fraction": future / pairs if pairs else None,
    }


def read_ranges(path):
    fields = defaultdict(list)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            fields[row["acquisition"], row["well"], row["field"]].append(
                float(row["final_early_hours"])
            )
    return summarize_times(fields)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("site", choices=("York", "Utah"))
    parser.add_argument("--plate", type=Path)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        receipt = read_ranges(args.source / args.site / "native_clocks.csv")
    elif args.site == "York":
        receipt = york(args.source)
    elif args.plate:
        receipt = utah_plate(args.source, args.plate)
    else:
        receipt = join_utah(args.source)
    print(json.dumps(receipt, sort_keys=True))

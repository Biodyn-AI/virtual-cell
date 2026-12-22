"""Reconstruct native Utah prefixes on RunPod from the publisher's compressed HDF5 chunks."""

import argparse
import csv
import gzip
import hashlib
import json
import struct
import zlib
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np


def native_address_shift(table, reader, userblock):
    """HDF5 releases return chunk addresses relative to either the file or the superblock."""
    reported = table.id.get_chunk_info_by_coord((0, 0)).byte_offset
    _, authentic = table.id.read_direct_chunk((0, 0))
    matches = []
    for shift in sorted({0, userblock}):
        reader.seek(reported + shift)
        if reader.read(24) == authentic[:24]:
            matches.append(shift)
    if len(matches) != 1:
        raise ValueError(f"Cannot resolve the native HDF5 user-block address {matches}")
    return matches[0]


def write_layout(path, output):
    import h5py

    with h5py.File(path) as h:
        table = h["tracks"]
        if (
            table.shuffle
            or table.fletcher32
            or table.compression != "gzip"
            or table.dtype != np.dtype("<f8")
        ):
            raise ValueError("Unsupported native table storage")
        fields, width = table.chunks
        if fields != table.shape[0] or fields != 12:
            raise ValueError("Unexpected native column count")
        with path.open("rb") as native:
            shift = native_address_shift(table, native, h.userblock_size)
        offsets = []
        for i in range(0, table.shape[1], width):
            info = table.id.get_chunk_info_by_coord((0, i))
            if info.filter_mask != 0:
                raise ValueError("Original source bypassed an HDF5 filter")
            offsets.append([shift + info.byte_offset, info.size])
        if offsets != sorted(offsets):
            raise ValueError("Original chunks require unordered streaming")
        layout = {
            "file": path.name,
            "rows": table.shape[1],
            "width": width,
            "offsets": offsets,
        }
    with gzip.open(output, "wt") as stream:
        json.dump(layout, stream, separators=(",", ":"))


def point_signature(loc, cell, frame, drug, times, masses, calibration):
    values = struct.pack("<4q10d", loc, cell, frame, drug, *times, *masses)
    if calibration is not None:
        values += struct.pack("<d", calibration)
    return hashlib.sha256(values).hexdigest()


def simple_closest(sorted_points, requested):
    first = sorted_points[0][0]
    distances = [abs((p[0] - first) - requested) for p in sorted_points]
    best = min(distances)
    if best > 1 / 6 + 1e-8:
        return None
    selected = next(i for i, d in enumerate(distances) if d <= best + 1e-8)
    if (selected and sorted_points[selected - 1][0] == sorted_points[selected][0]) or (
        selected + 1 < len(sorted_points)
        and sorted_points[selected + 1][0] == sorted_points[selected][0]
    ):
        return None
    return selected


def time_signature(location, track, first_frame, final_frame, first_time, final_time):
    fields = struct.pack(
        "<4q2d", location, track, first_frame, final_frame, first_time, final_time
    )
    return hashlib.sha256(fields).hexdigest()


def add_field(cells, location, calibration, verified, clocks=None):
    for track, native in cells.items():
        if len(native) < 5:
            continue
        points = sorted(native, key=lambda x: x[0])
        early = [simple_closest(points, h) for h in (0, 0.5, 1, 1.5, 2)]
        if None in early or len(set(early)) != 5:
            continue
        times = [points[i][0] - points[0][0] for i in early]
        masses = [struct.unpack("<d", points[i][3])[0] for i in early]
        if not all(np.isfinite(v) and v > 0 for v in masses):
            continue
        outcome = None
        if calibration:
            late = simple_closest(points, 4)
            if late is not None:
                value = struct.unpack("<d", points[late][3])[0]
                if np.isfinite(value) and value > 0:
                    outcome = value
        if clocks is not None:
            decision = points[early[-1]]
            clocks[location, track] = time_signature(
                location, track, points[0][1], decision[1], points[0][0], decision[0]
            )
        verified[location, track] = point_signature(
            location, track, points[0][1], points[0][2], times, masses, outcome
        )


def fetch_remote(layout, url, calibration, with_clocks=False):
    width = layout["width"]
    count = layout["rows"]
    clock_signatures = {} if with_clocks else None
    verified = {}
    cells = defaultdict(list)
    location = None
    cursor = 0
    with urlopen(url, timeout=100) as response:
        for i, (start, size) in enumerate(layout["offsets"]):
            while cursor < start:
                discard = response.read(min(1024**2, start - cursor))
                if not discard:
                    raise ValueError("Unexpected end of original source")
                cursor += len(discard)
            compressed = response.read(size)
            if len(compressed) != size:
                raise ValueError("Truncated HDF5 source chunk")
            cursor += size
            raw = zlib.decompress(compressed)
            if len(raw) != 12 * width * 8:
                raise ValueError("Invalid native HDF5 array sizes")
            native_rows = min(width, count - i * width)

            # Expose only physical metadata as numbers. The mass buffer stays
            # opaque until an early landmark or permitted calibration ID wins.
            def vector(column, content=raw, rows=native_rows):
                return np.frombuffer(
                    content, dtype="<f8", count=rows, offset=column * width * 8
                )

            drugs = vector(10)
            selected = np.flatnonzero((drugs == 1) | (drugs == 2))
            if len(selected) == 0:
                continue
            t, ids, loc, frames = [vector(k) for k in (3, 4, 7, 8)]
            for j in selected:
                if ids[j] <= 0 or frames[j] <= 0 or not np.isfinite(t[j]):
                    continue
                lab_location = int(loc[j])
                if lab_location != location:
                    if location is not None:
                        if lab_location < location:
                            raise ValueError("Native physical fields out of order")
                        add_field(
                            cells, location, calibration, verified, clock_signatures
                        )
                        cells.clear()
                    location = lab_location
                byte = 8 * (2 * width + j)
                cells[int(ids[j])].append(
                    (float(t[j]), int(frames[j]), int(drugs[j]), raw[byte : byte + 8])
                )
        if location is not None:
            add_field(cells, location, calibration, verified, clock_signatures)
    report = summarized(verified)
    if clock_signatures is not None:
        report["native_clock_sha256"] = summarized(clock_signatures)["numeric_sha256"]
    return report


def summarized(verified):
    canonical = "\n".join(
        f"{loc} {track} {value}" for (loc, track), value in sorted(verified.items())
    )
    return {
        "enrolled": len(verified),
        "numeric_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
    }


def local_csv(panel, with_clocks=False):
    with (panel / "calibration.csv").open() as stream:
        cal = {r["track_id"]: float(r["mass_at_4h"]) for r in csv.DictReader(stream)}
    verified = {}
    with (panel / "early.csv").open() as stream:
        for row in csv.DictReader(stream):
            loc, cell = int(row["native_location"]), int(row["native_track"])
            times = [float(row[f"time{i}"]) for i in range(5)]
            masses = [float(row[f"mass{i}"]) for i in range(5)]
            verified[loc, cell] = point_signature(
                loc,
                cell,
                int(row["origin_frame"]),
                2 if row["background"] == "DMSO" else 1,
                times,
                masses,
                cal.get(row["track_id"]),
            )
    report = summarized(verified)
    if with_clocks:
        with (panel / "early.csv").open() as stream:
            cell_ids = {
                r["track_id"]: (int(r["native_location"]), int(r["native_track"]))
                for r in csv.DictReader(stream)
            }
        with (panel / "native_clocks.csv").open() as stream:
            signatures = {}
            for r in csv.DictReader(stream):
                key = cell_ids[r["track_id"]]
                signatures[key] = time_signature(
                    *key,
                    int(r["first_frame"]),
                    int(r["final_early_frame"]),
                    float(r["first_hours"]),
                    float(r["final_early_hours"]),
                )
        if set(signatures) != set(verified):
            raise ValueError(
                "Physical clock sidecar does not cover every enrolled cell"
            )
        report["native_clock_sha256"] = summarized(signatures)["numeric_sha256"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    layout_parser = sub.add_parser("layout")
    layout_parser.add_argument("source", type=Path)
    layout_parser.add_argument("output", type=Path)
    remote = sub.add_parser("remote")
    remote.add_argument("layout", type=Path)
    remote.add_argument("registry", type=Path)
    remote.add_argument("figshare", type=Path)
    local = sub.add_parser("local")
    local.add_argument("panel", type=Path)
    remote.add_argument("--clocks", action="store_true")
    local.add_argument("--clocks", action="store_true")
    args = parser.parse_args()
    if args.action == "layout":
        write_layout(args.source, args.output)
    elif args.action == "local":
        print(json.dumps(local_csv(args.panel, args.clocks), sort_keys=True))
    else:
        with gzip.open(args.layout, "rt") as stream:
            layout = json.load(stream)
        registry = json.loads(args.registry.read_text())
        pub = json.loads(args.figshare.read_text())
        record = next(v for v in registry["sources"] if v["file"] == layout["file"])
        original = next(v for v in pub["files"] if v["name"] == layout["file"])
        print(
            json.dumps(
                fetch_remote(
                    layout,
                    original["download_url"],
                    record["date"] == registry["calibration_date"],
                    args.clocks,
                ),
                sort_keys=True,
            )
        )

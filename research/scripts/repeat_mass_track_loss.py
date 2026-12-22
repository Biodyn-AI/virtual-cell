"""Describe eight-hour association loss in original calibration fields from York and Utah."""

import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from repeat_dry_mass_archive_audit import audit_original
from repeat_dry_mass_york_centroid import relink
from repeat_morphology_mass_physical import native_chunks
from repeat_morphology_mass_prefix_review import location
from repeat_morphology_mass_endpoint_review import nearest
from repeat_morphology_mass_tracking import native_field


def terminal_candidates(parent, following, starts):
    """Count new nearby tracks at the next frame and qualify a two-object signature."""
    newborn = [
        row
        for row in following
        if row[2] > 0
        and starts[int(row[2])] == parent[0] + 1
        and np.linalg.norm(row[3:5] - parent[3:5]) <= 40
    ]
    if len(newborn) != 2 or not (np.isfinite(parent[5]) and parent[5] > 0):
        return len(newborn), 0, 0
    ratio = np.array([row[5] for row in newborn]) / parent[5]
    mass_pair = bool(
        np.all((ratio >= 0.2) & (ratio <= 0.8)) and 0.65 <= ratio.sum() <= 1.35
    )
    lineage_pair = bool(parent[7] > 0 and all(row[7] == parent[7] for row in newborn))
    return len(newborn), int(mass_pair), int(lineage_pair)


def one_field(points, cells, site, position):
    """The last physical parent and proposed children must occur by the eight-hour target."""
    frame_values = points[:, 0].astype(int)
    frames = {f: points[frame_values == f] for f in np.unique(frame_values)}
    ordered = np.asarray(sorted(frames))
    hours = np.array([frames[f][0, 1] for f in ordered])
    starts = {}
    for f in ordered:
        for identity in frames[f][:, 2].astype(int):
            starts.setdefault(identity, f)
    output = {}
    for cell in cells:
        k = cell["track_id"]
        identity = int(cell["native_id"])
        record = points[points[:, 2] == identity]
        if not len(record):
            raise ValueError(f"Original calibration ID missing {k}")
        if site == "York":
            end = int(cell["origin_frame"]) + 80
            sought = end / 10
            target = end if end in frames else None
            current = record[record[:, 0] == end]
        else:
            sought = float(cell["origin_hours"]) + 8
            i = nearest(hours, sought)
            target = None if i is None else ordered[i]
            j = nearest(record[:, 1], sought)
            current = record[[]] if j is None else record[[j]]
        official = int(any(np.isfinite(row[5]) and row[5] > 0 for row in current))
        last = record[record[:, 1] <= sought + 1e-8]
        near = conserve = lineage = None
        sibling = None
        if target is not None and len(last):
            terminal = last[np.argmax(last[:, 0])]
            next_frame = int(terminal[0]) + 1
            relatives = frames[target]
            sibling = int(
                terminal[7] > 0
                and np.any(
                    (relatives[:, 7] == terminal[7]) & (relatives[:, 2] != identity)
                )
            )
            if not official and next_frame <= target and next_frame in frames:
                near, conserve, lineage = terminal_candidates(
                    terminal, frames[next_frame], starts
                )
        link, same = position[k]
        output[k] = {
            "official_finite": official,
            "field_frame": int(target is not None),
            "position_finite": int(link is not None),
            "same_detection": same,
            "next_frame_new_ids_within_40px": near,
            "pair_mass_sum_plausible": conserve,
            "pair_same_source_lineage": lineage if site == "York" else None,
            "different_id_same_lineage_at_horizon": sibling if site == "York" else None,
        }
    return output


def york_field(study, cells):
    with io.BytesIO() as raw:
        job = study["job"]
        audit_original(job, {(job[0], Path(job[3]).stem): study}, copy_to=raw)
        raw.seek(0)
        stream = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
        next(csv.reader(stream))
        records = list(csv.DictReader(stream))
    headers = {k.casefold(): k for k in records[0]}
    points = []
    for row in records:
        frame = int(row["Frame"])
        vals = [row[headers[f"pixel position {axis} (pixels)"]] for axis in ("x", "y")]
        points.append(
            [
                frame,
                frame / 10,
                float(row["Tracking ID"] or -1),
                *[float(v or "nan") for v in vals],
                float(row["Dry Mass (pg)"] or "nan"),
                float(row[headers["area (µm²)".casefold()]] or "nan"),
                float(row["Lineage ID"] or -1),
            ]
        )
    starts = {r["native_id"]: int(r["origin_frame"]) + 20 for r in cells}
    links = relink(records, starts, steps=60)
    pos = {r["track_id"]: links[r["native_id"]] for r in cells}
    return one_field(np.asarray(points), cells, "York", pos)


def utah_fields(root, study, cells):
    roster = defaultdict(list)
    for r in cells:
        roster[location(r["field"])].append(r)
    layout = json.load(
        gzip.open(root / (Path(study["source_file"]).stem + ".json.gz"), "rt")
    )
    members = []
    current = None
    output = {}

    def consume(field, blocks):
        values = np.concatenate(blocks)
        points = np.column_stack([values, np.full(len(values), -1.0)])
        rows = roster[field]
        geom = np.column_stack([np.arange(len(points)), points[:, [0, 1, 2, 3, 4]]])
        links = native_field(geom, rows)
        pos = {
            k: (
                None
                if idx is None or not np.isfinite(points[idx, 5]) or points[idx, 5] <= 0
                else points[idx, 5],
                same,
            )
            for k, (idx, same) in links.items()
        }
        return one_field(points, rows, "Utah", pos)

    for block in native_chunks(study["url"], layout, study["source_md5"]):
        accepted = np.flatnonzero(
            np.isin(block[7], list(roster))
            & (block[8] > 0)
            & np.isfinite(block[0] + block[1] + block[3])
        )
        for field in np.unique(block[7, accepted]).astype(int):
            if current is not None and field != current:
                if current > field:
                    raise ValueError("Unsorted physical fields")
                output.update(consume(current, members))
                members = []
            current = field
            within = accepted[block[7, accepted] == field]
            members.append(block[np.ix_([8, 3, 4, 0, 1, 2, 5], within)].T)
    if current is not None:
        output.update(consume(current, members))
    return output


def original(root, job_name):
    with (root / "issued.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["role"] == "calibration"]
    output = {}
    expected = set()
    for study in json.loads((root / "registry.json").read_text())["records"]:
        if (
            study["role"] != "calibration"
            or study.get("source_file", study["site"]) != job_name
        ):
            continue
        keys = (
            ("site", "date", "drug", "field")
            if study["site"] == "York"
            else ("site", "date")
        )
        cells = [r for r in rows if all(r[k] == study[k] for k in keys)]
        expected.update(r["track_id"] for r in cells)
        field = (
            york_field(study, cells)
            if study["site"] == "York"
            else utah_fields(root, study, cells)
        )
        if set(field) & set(output):
            raise ValueError("Duplicate calibration cell")
        output.update(field)
    if not output or set(output) != expected:
        raise ValueError("Incomplete eight-hour calibration roster")
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("job_name")
    print(
        json.dumps(original(**vars(cli.parse_args())), sort_keys=True, allow_nan=False)
    )

"""Reproduce the registered position-only eight-hour links from one remote source at a time."""

import argparse
import csv
import gzip
import io
import json
import math
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
from repeat_dry_mass_archive_audit import audit_original
from repeat_dry_mass_source import digest
from repeat_dry_mass_york_centroid import relink
from repeat_morphology_mass_extension import verify
from repeat_morphology_mass_gate import validate
from repeat_morphology_mass_physical import native_chunks
from repeat_morphology_mass_prefix_review import location
from repeat_morphology_mass_tracking import native_field


def stream_fields(chunks, cells):
    roster = defaultdict(list)
    for cell in cells:
        roster[location(cell["field"])].append(cell)
    current = None
    geometry = []
    opaque = []
    output = {}

    def finish(field):
        points = np.row_stack(geometry)
        # Local row IDs refer only to this physical field. The mass bytes stay
        # opaque until the frozen association function has selected a row.
        points = np.column_stack((np.arange(len(points)), points))
        masses = np.concatenate(opaque)
        for track, (idx, same) in native_field(points, roster[field]).items():
            value = (
                None if idx is None else struct.unpack("<d", masses[idx].tobytes())[0]
            )
            output[track] = (
                value
                if value is not None and math.isfinite(value) and value > 0
                else None,
                same,
            )

    for block in chunks:
        accepted = (
            np.isin(block[7], list(roster))
            & (block[8] > 0)
            & np.isfinite(block[0] + block[1] + block[3])
        )
        selected = np.flatnonzero(accepted)
        for field in np.unique(block[7, selected]).astype(int):
            if current is not None and field != current:
                if field < current:
                    raise ValueError("Original physical fields are out of order")
                finish(current)
                geometry.clear()
                opaque.clear()
            current = field
            idx = selected[block[7, selected] == field]
            geometry.append(block[np.ix_([8, 3, 4, 0, 1], idx)].T)
            opaque.append(block[2, idx].view("V8"))
    if current is not None:
        finish(current)
    if set(output) != {r["track_id"] for r in cells}:
        raise ValueError("Incomplete streamed physical source")
    return output


def one(root, source_name, primary_sha, extra_sha, registration_sha, transport_sha):
    primary = root / "f32_joint_numeric_seal.json"
    validate(primary, root / "registry.json", root / "issued.csv", primary_sha)
    verify(
        root / "F35/f35_joint_numeric_seal.json",
        primary,
        root / "issued.csv",
        extra_sha,
    )
    projector = root / "geometry_code"
    receipt = root / "geometry_plan_receipt.json"
    if (
        digest(receipt) != registration_sha
        or digest(projector / Path(__file__).name) != transport_sha
    ):
        raise ValueError("Wrong or unregistered position-only projection")
    plan = json.loads(receipt.read_text())
    if plan["projector_sha256"] != digest(
        projector / "repeat_morphology_mass_tracking.py"
    ) or plan["issued_sha256"] != digest(root / "issued.csv"):
        raise ValueError("Physical position rule or roster differs")
    with (root / "issued.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["role"] == "test"]
    output = {}
    registry = json.loads((root / "registry.json").read_text())
    for source in registry["records"]:
        if source["role"] != "test":
            continue
        if source["site"] == "Utah" and source["source_file"] == source_name:
            with gzip.open(root / (Path(source_name).stem + ".json.gz"), "rt") as f:
                layout = json.load(f)
            cells = [
                r for r in rows if r["site"] == "Utah" and r["date"] == source["date"]
            ]
            return stream_fields(
                native_chunks(source["url"], layout, source["source_md5"]), cells
            )
        if source["site"] != "York" or source_name != "York":
            continue
        cells = [
            r
            for r in rows
            if r["site"] == "York"
            and all(r[k] == source[k] for k in ("date", "drug", "field"))
        ]
        starts = {r["native_id"]: int(r["origin_frame"]) + 20 for r in cells}
        ids = {r["native_id"]: r["track_id"] for r in cells}
        with io.BytesIO() as raw:
            job = source["job"]
            audit_original(job, {(job[0], Path(job[3]).stem): source}, copy_to=raw)
            raw.seek(0)
            stream = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
            next(csv.reader(stream))
            found = relink(csv.DictReader(stream), starts, steps=60)
        output.update({ids[k]: v for k, v in found.items()})
    if not output:
        raise ValueError("Unknown or empty receiving record")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for name in (
        "source_name",
        "primary_sha",
        "extra_sha",
        "registration_sha",
        "transport_sha",
    ):
        parser.add_argument(name)
    print(json.dumps(one(**vars(parser.parse_args())), sort_keys=True, allow_nan=False))

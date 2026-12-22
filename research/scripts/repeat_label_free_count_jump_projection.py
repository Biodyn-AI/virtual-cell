"""Project one registered JUMP brightfield and the count only for permitted calibration fields."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from repeat_label_free_count_features import measure, save_plane
from repeat_label_free_count_issue import digest, protected_json
from repeat_label_free_count_jump import native_request


def integer(s):
    n = float(s)
    if n < 0 or int(n) != n:
        raise ValueError("Nonintegral source object count or identity")
    return int(n)


def read_count(payload, row):
    table = csv.DictReader(
        io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8-sig", newline="")
    )
    matched = []
    for r in table:
        if (
            r["Metadata_Plate"] != row["plate"]
            or r["Metadata_Well"] != row["well"]
            or integer(r["Metadata_Site"]) != integer(row["field"])
        ):
            continue
        if Path(r["FileName_OrigDNA"]).name != Path(row["dna"]).name:
            raise ValueError("Source fluorescence identity differs")
        matched.append(
            {
                "count": integer(r["Count_Nuclei"]),
                "including_edges": integer(r["Count_NucleiIncludingEdges"]),
                "image_number": integer(r["ImageNumber"]),
            }
        )
    if len(matched) != 1:
        raise ValueError("Source measurement must resolve to one field")
    return matched[0]


def read_nuclei(payload, image_number):
    table = csv.reader(
        io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8-sig", newline="")
    )
    cols = next(table)
    img = cols.index("ImageNumber")
    obj = next(
        (
            cols.index(k)
            for k in (
                "ObjectNumber",
                "Number_Object_Number",
                "Nuclei_Number_Object_Number",
            )
            if k in cols
        ),
        None,
    )
    if obj is None:
        raise ValueError("No verified native object identity")
    found = set()
    for r in table:
        if integer(r[img]) != image_number:
            continue
        key = integer(r[obj])
        if key <= 0 or key in found:
            raise ValueError(
                "Native object identity duplicates or lacks a positive label"
            )
        found.add(key)
    return len(found)


def fetch(root, key, name):
    # The source area is separate from masked model inputs. Archive counted object tables in compressed form.
    gz = name.endswith(".csv.gz")
    out = root / name
    if out.exists():
        return gzip.decompress(out.read_bytes()) if gz else out.read_bytes()
    response = native_request("GET", key)
    response.raise_for_status()
    raw = response.content
    tmp = out.with_suffix(out.suffix + ".partial")
    tmp.write_bytes(gzip.compress(raw, compresslevel=3, mtime=0) if gz else raw)
    tmp.replace(out)
    return raw


def project(stage, workers, download_only=False):
    roster = stage / "source_roster.json"
    registered = json.loads((stage / "registration.json").read_text())
    if registered["source_roster_sha256"] != digest(roster):
        raise ValueError("Physical registration changed")
    rows = json.loads(roster.read_text())

    def one(row):
        root = stage / "physical" / row["id"]
        root.mkdir(parents=True, exist_ok=True)
        name = root / "projected.json"
        if name.exists():
            return
        frame = fetch(root, row["brightfield"], "brightfield.tif")
        calibration = None
        if row["role"] == "calibration":
            images = fetch(root, row["image_table"], "calibration_images.csv.gz")
            measured = read_count(images, row)
            calibration = measured["count"]
            protected_json(
                root / "calibration_source.json",
                dict(measured, source_sha256=hashlib.sha256(images).hexdigest()),
            )
        if download_only:
            protected_json(
                root / "masked_download.json",
                {
                    "id": row["id"],
                    "role": row["role"],
                    "native_sha256": hashlib.sha256(frame).hexdigest(),
                },
            )
            return
        plane = np.squeeze(tifffile.imread(io.BytesIO(frame)))
        if plane.ndim != 2:
            raise ValueError(
                "Native primary brightfield is not a single-channel single-plane field"
            )
        registration = {
            "id": row["id"],
            "group": row["group"],
            "role": row["role"],
            "pixels_sha256": hashlib.sha256(plane.tobytes()).hexdigest(),
            "native_sha256": hashlib.sha256(frame).hexdigest(),
            "shape": list(plane.shape),
            "dtype": str(plane.dtype),
            "features": measure(plane),
        }
        save_plane(root / "masked_brightfield.npz", plane)
        if calibration is not None:
            registration["calibration_count"] = calibration
        protected_json(name, registration)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, rows))


def original_audit(stage, workers):
    enrolled = [
        r
        for r in json.loads((stage / "source_roster.json").read_text())
        if r["role"] == "calibration"
    ]

    def one(row):
        root = stage / "physical" / row["id"]
        count = json.loads((root / "calibration_source.json").read_text())
        p = root / "independent_object_recount.json"
        if p.exists():
            return
        objects = fetch(root, row["object_table"], "calibration_nuclei.csv.gz")
        n = read_nuclei(objects, count["image_number"])
        protected_json(
            p,
            {
                "registered_count": count["count"],
                "native_unique_objects": n,
                "agrees": n == count["count"],
                "source_sha256": hashlib.sha256(objects).hexdigest(),
            },
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, enrolled))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument(
        "--action", choices=["source", "masked", "audit_cal"], default="masked"
    )
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.action == "audit_cal":
        original_audit(a.stage, a.workers)
    else:
        project(a.stage, a.workers, download_only=a.action == "source")

"""Preserve original Seattle labels and Leiden wells with separate early and released projections."""

import argparse
import csv
import hashlib
import json
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from numcodecs import Blosc

BUCKET = "https://allencell.s3.amazonaws.com/"
SEATTLE = "aics/nuc-morph-dataset/hipsc_fov_nuclei_timelapse_dataset/hipsc_fov_nuclei_timelapse_data_used_for_analysis/"
COLONIES = {
    "20200323_05_large": "baseline_colonies_fov_timelapse_dataset",
    "20200323_06_medium": "baseline_colonies_fov_timelapse_dataset",
    "20200323_09_small": "baseline_colonies_fov_timelapse_dataset",
    "20230720_01_control": "feeding_control_fov_timelapse_dataset",
}
LEIDEN = {
    "20200624_Exp266_72hrslive_Summarydata.txt": "1d62ef0f0f2350b1262fb5175565ee574b5ee4f9",
    "20200630_Exp268_Nikon2_72hrslive_Summarydata.txt": "40e757ea47304cd9a601c277b6b69f58f30177b5",
    "20200707_Exp272_72hrslive_SummaryData.txt": "7d98cd861bf4cf3e736357a8fa72aaf8e2331e4c",
}
LEIDEN_URL = "https://raw.githubusercontent.com/lacdr-tox/heldring-E2S-modeling/4b8728bbef3f82439e04730cf77c6962e30124ad/GFP_analysis/data/"
CONDITIONS = {"medium": "primary", "DMSO_T1": "vehicle", "DMSO_T2": "vehicle"}
_connections = threading.local()


def allowed_hours(released):
    return (36,) if released else tuple(range(25))


def get(url, params=None):
    if not hasattr(_connections, "http"):
        _connections.http = requests.Session()
    for attempt in range(5):
        try:
            response = _connections.http.get(url, params=params, timeout=(15, 60))
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def leiden_fields(path, hours):
    """Select labels and clocks before converting a value; aggregate only matched fields."""
    fields = []
    wells = defaultdict(dict)
    with path.open() as stream:
        for record in csv.DictReader(stream, delimiter="\t"):
            condition = record["treatment"]
            if (
                condition not in CONDITIONS
                or record["variable"] != "imageCountParentObj"
            ):
                continue
            hour = int(record["timeID"]) - 1
            if hour not in hours:
                continue
            well, position = record["locationID"].rsplit("_", 1)
            key = (record["plateID"], record["cell_line"], well, condition, hour)
            count = float(record["value"])
            if (
                not np.isfinite(count)
                or count < 0
                or count != int(count)
                or position in wells[key]
            ):
                raise ValueError(
                    f"Invalid original count or duplicated physical field in {key}"
                )
            wells[key][position] = count
            fields.append(
                {
                    "acquisition": key[0],
                    "line": key[1],
                    "physical_group": well,
                    "field": position,
                    "condition": condition,
                    "hour": hour,
                    "count": count,
                }
            )
    groups = []
    for (date, line, well, condition, hour), pair in sorted(wells.items()):
        if set(pair) != {"1", "2"}:
            raise ValueError(f"Missing original Leiden field for {date}/{well}/{hour}")
        groups.append(
            {
                "site": "Leiden",
                "acquisition": date,
                "line": line,
                "physical_group": well,
                "condition": condition,
                "role": CONDITIONS[condition],
                "hour": hour,
                "count": sum(pair.values()) / 2,
            }
        )
    return groups, fields


def labels_from_pack(pack, dtype, slice_size):
    """The same nucleus may span multiple z slices. Preserve its ID once per volume."""
    present = set()
    for member in pack.namelist():
        if member == "manifest.json":
            continue
        chunk = pack.read(member)
        if hashlib.md5(chunk).hexdigest() != member:
            raise ValueError(
                "Original S3 slice digest differs from its stored identifier"
            )
        plane = np.frombuffer(Blosc().decode(chunk), dtype=dtype)
        if plane.size != slice_size:
            raise ValueError("Decoded plane dimensions disagree with OME-Zarr metadata")
        present.update(np.unique(plane).tolist())
    present.discard(0)
    return sorted(present)


def list_slices(prefix, depth):
    xml = ET.fromstring(get(BUCKET, {"list-type": "2", "prefix": prefix}))
    if xml.findtext("{*}IsTruncated") != "false":
        raise ValueError("Incomplete original z-slice listing")
    slices = {
        x.findtext("{*}Key"): x.findtext("{*}ETag").strip('"')
        for x in xml.findall("{*}Contents")
    }
    if set(slices) != {f"{prefix}{z}/0/0" for z in range(depth)}:
        raise ValueError("Original volume is missing a z-slice")
    return slices


def save_volume(folder, prefix, hour, metadata, workers):
    target = folder / f"hour_{hour:02}.zip"
    if not target.is_file():
        slices = list_slices(f"{prefix}0/{hour * 12}/0/", metadata["shape"][2])
        # Identical z-slices, commonly empty planes, share their verified source bytes.
        unique = {tag: key for key, tag in slices.items()}
        part = target.with_suffix(".partial")
        with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as pack:
            pack.writestr("manifest.json", json.dumps(slices, sort_keys=True))
            for (tag, key), chunk in zip(
                unique.items(),
                workers.map(get, [BUCKET + k for k in unique.values()]),
                strict=True,
            ):
                if hashlib.md5(chunk).hexdigest() != tag:
                    raise ValueError(f"Invalid original S3 compressed slice {key}")
                pack.writestr(tag, chunk)
        part.replace(target)
    with zipfile.ZipFile(target) as pack:
        labels = labels_from_pack(
            pack, metadata["dtype"], int(np.prod(metadata["chunks"]))
        )
    return labels, sha256(target)


def seattle_colony(source, colony, hours):
    folder = source / "seattle" / colony
    folder.mkdir(exist_ok=True, parents=True)
    prefix = f"{SEATTLE}{COLONIES[colony]}/{colony}/seg.ome.zarr/"
    for name in (".zattrs", "0/.zarray"):
        dest = folder / name.split("/")[-1]
        if not dest.is_file():
            dest.write_bytes(get(BUCKET + prefix + name))
    meta = json.loads((folder / ".zarray").read_bytes())
    attrs = json.loads((folder / ".zattrs").read_bytes())["multiscales"][0]
    shape = meta["shape"]
    if (
        [a["name"] for a in attrs["axes"]] != list("tczyx")
        or attrs["axes"][0]["unit"] != "minute"
        or shape[0] <= 12 * max(hours)
        or meta["chunks"] != [1, 1, 1, *shape[-2:]]
        or meta["dtype"] != "<u2"
        or attrs["datasets"][0]["coordinateTransformations"][0]["scale"][0] != 5
    ):
        raise ValueError(
            f"Original count dimensions or instrument clock changed for {colony}"
        )
    rows, receipt = [], {}
    with ThreadPoolExecutor(12) as workers:
        for hour in hours:
            labels, digest = save_volume(folder, prefix, hour, meta, workers)
            receipt[str(hour)] = {
                "archive_sha256": digest,
                "distinct_positive_labels": labels,
            }
            rows.append(
                {
                    "site": "Seattle",
                    "acquisition": colony.split("_")[0],
                    "line": "hiPSC",
                    "physical_group": colony,
                    "condition": "baseline",
                    "role": "primary",
                    "hour": hour,
                    "count": len(labels),
                }
            )
            print(colony, hour, "verified", flush=True)
    return rows, receipt


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def project(source, released=False):
    hours = allowed_hours(released)
    source.mkdir(parents=True, exist_ok=True)
    phase = "late" if released else "early"
    rows, fields, sources = [], [], {}
    for name, blob_id in LEIDEN.items():
        dest = source / "leiden" / name
        dest.parent.mkdir(exist_ok=True)
        if not dest.is_file():
            dest.write_bytes(get(LEIDEN_URL + name))
        raw = dest.read_bytes()
        if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != blob_id:
            raise ValueError(f"Original Leiden table {name} has changed")
        group, observed = leiden_fields(dest, hours)
        rows.extend(group)
        fields.extend(observed)
        sources[name] = sha256(dest)
    write_csv(source / f"leiden_{phase}_fields.csv", fields)
    # Four small groups use distinct directories. Limit total HTTP concurrency.
    with ThreadPoolExecutor(3) as executor:
        futures = {
            c: executor.submit(seattle_colony, source, c, hours) for c in COLONIES
        }
        for c, job in futures.items():
            group, audit = job.result()
            rows.extend(group)
            sources[c] = audit
    groups = defaultdict(list)
    for row in rows:
        key = tuple(
            row[k]
            for k in ("site", "acquisition", "line", "physical_group", "condition")
        )
        groups[key].append(row["hour"])
    if any(sorted(times) != list(hours) for times in groups.values()):
        raise ValueError("Site or physical trajectory lacks a scheduled count")
    write_csv(source / f"{phase}_counts.csv", rows)
    write_json(
        source / f"{phase}_sources.json",
        {
            "phase": phase,
            "hours": hours,
            "source_files": sources,
            "counts_sha256": sha256(source / f"{phase}_counts.csv"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--release",
        type=Path,
        help="directory with the verified F30 cross-site numeric seal",
    )
    args = parser.parse_args()
    if args.release is not None:
        from repeat_native_growth_seal import verify

        verify(args.release, args.source)
    project(args.source, args.release is not None)

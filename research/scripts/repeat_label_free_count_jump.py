"""Enroll two disjoint JUMP vehicle panels using only plate, filename and instrument metadata."""

import argparse
import csv
import gzip
import hashlib
import json
import re
import time
import urllib.parse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from repeat_label_free_count_issue import digest, protected_json

SITES = (5, 10)
VEHICLE = "JCP2022_033924"


def rank(category, value):
    return hashlib.sha256(f"f54/{category}/{value}".encode()).digest()


def batch_date(batch):
    found = re.search(r"(20[12]\d)[_-]?([01]\d)[_-]?([0-3]\d)", batch)
    if not found:
        raise ValueError(f"No original date in {batch}")
    return "".join(found.groups())


def native_refs(site, batch, plate, well, field):
    if site == 5:
        unit = f"{plate}-{well}-{field}"
    elif site == 10:
        unit = well
    else:
        raise ValueError("Unregistered source")
    root = f"cpg0016-jump/source_{site}/workspace/analysis/{batch}/{plate}/analysis/{unit}/"
    return {"image_table": root + "Image.csv", "object_table": root + "Nuclei.csv"}


def choose_wells(rows, vehicle, plate):
    by_well = defaultdict(dict)
    for r in rows:
        well, field = r["Metadata_Well"], r["Metadata_Site"]
        if well not in vehicle:
            continue
        if not r["URL_OrigBrightfield"] or not r["URL_OrigDNA"]:
            continue
        if field in by_well[well] and by_well[well][field] != r:
            raise ValueError("Conflicting optical field metadata")
        by_well[well][field] = r
    selected = []
    for well in sorted(by_well, key=lambda w: rank("well", plate + "/" + w))[:6]:
        first = min(
            by_well[well], key=lambda f: rank("field", plate + "/" + well + "/" + f)
        )
        selected.append(by_well[well][first])
    return selected


def excluded_plates(previous, audit):
    seen = {i: set() for i in SITES}
    for sub in json.loads(audit.read_text())["archived_experiments"]:
        p = previous / sub / "inputs.npz"
        with np.load(p, allow_pickle=False) as archive:
            for i in SITES:
                k = f"plates{i}"
                if k in archive:
                    seen[i].update(str(k) for k in archive[k].flat)
        reg = p.parent / "registry.json"
        if reg.exists():
            spec = json.loads(reg.read_text())
            plates = spec.get("plates", [])
            if isinstance(plates, list):
                for r in plates:
                    if not isinstance(r, dict):
                        continue
                    for i in SITES:
                        if r.get("Metadata_Source") == f"source_{i}":
                            seen[i].add(r["Metadata_Plate"])
    for i in SITES:
        prefix = f"source_{i}__"
        for pattern in [
            f"source/{prefix}*.parquet",
            f"*/source/{prefix}*.parquet",
            f"*/*/source/{prefix}*.parquet",
        ]:
            seen[i].update(p.stem[len(prefix) :] for p in previous.glob(pattern))
    return seen


def s3url(key):
    return "https://cellpainting-gallery.s3.amazonaws.com/" + urllib.parse.quote(
        key, safe="/"
    )


def native_request(method, key):
    for attempt in range(5):
        try:
            reply = requests.request(method, s3url(key), timeout=(20, 70))
            if reply.status_code in {429, 500, 502, 503, 504}:
                reply.raise_for_status()
            return reply
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def fetch_metadata(stage, site, batch, plate):
    path = stage / "metadata" / f"{site}_{plate}_load_data.csv.gz"
    if not path.exists():
        key = f"cpg0016-jump/source_{site}/workspace/load_data_csv/{batch}/{plate}/load_data.csv"
        resp = native_request("GET", key)
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        header = resp.content.split(b"\n", 1)[0].decode("utf-8-sig")
        columns = next(csv.reader([header.strip()]))
        if any(c.startswith(("Count_", "Nuclei_", "Cells_")) for c in columns):
            raise ValueError("Load-data metadata contains target measurements")
        partial = path.with_suffix(".partial")
        partial.write_bytes(gzip.compress(resp.content, mtime=0))
        partial.replace(path)
    with gzip.open(path, "rt", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def present(key):
    response = native_request("HEAD", key)
    if response.status_code in (403, 404):
        return False
    response.raise_for_status()
    return True


def register(previous, stage, audit):
    stage.mkdir(exist_ok=True, parents=True)
    (stage / "metadata").mkdir(exist_ok=True)
    prior = excluded_plates(previous, audit)
    src = previous / "source"
    by_day = defaultdict(list)
    vehicle = defaultdict(set)
    with gzip.open(src / "plate.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            si = r["Metadata_Source"]
            plate = r["Metadata_Plate"]
            batch = r["Metadata_Batch"]
            if (
                si not in {f"source_{i}" for i in SITES}
                or r["Metadata_PlateType"] != "COMPOUND"
            ):
                continue
            site = int(si.split("_")[1])
            if plate not in prior[site]:
                by_day[(site, batch_date(batch))].append((batch, plate))
    pairs = {plate for group in by_day.values() for _, plate in group}
    with gzip.open(src / "well.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if r["Metadata_JCP2022"] == VEHICLE and r["Metadata_Plate"] in pairs:
                vehicle[(r["Metadata_Source"], r["Metadata_Plate"])].add(
                    r["Metadata_Well"]
                )

    def one(spec):
        (site, day), plates = spec
        omitted = []
        for batch, plate in sorted(
            plates, key=lambda z: rank("plate", str(site) + "/" + z[1])
        ):
            wells = vehicle[(f"source_{site}", plate)]
            if len(wells) < 6:
                omitted.append([plate, "fewer than six mapped vehicles"])
                continue
            candidates = choose_wells(
                fetch_metadata(stage, site, batch, plate),
                wells,
                str(site) + "/" + plate,
            )
            if len(candidates) < 6:
                omitted.append([plate, "fewer than six imaged mapped vehicles"])
                continue
            enrolled = []
            for r in candidates:
                if (r["Metadata_Batch"], r["Metadata_Plate"]) != (batch, plate):
                    raise ValueError("Native metadata joins to a different plate")
                well, field = r["Metadata_Well"], r["Metadata_Site"]
                refs = native_refs(site, batch, plate, well, field)
                key = r["URL_OrigBrightfield"].removeprefix(
                    "s3://cellpainting-gallery/"
                )
                # Presence only: object export sizes could disclose the approximate target count.
                if not all(present(k) for k in [key, *refs.values()]):
                    break
                enrolled.append(
                    {
                        "site": site,
                        "group": day,
                        "batch": batch,
                        "plate": plate,
                        "well": well,
                        "field": field,
                        "id": f"{site}/{plate}/{well}/{field}",
                        "brightfield": key,
                        "dna": r["URL_OrigDNA"].removeprefix(
                            "s3://cellpainting-gallery/"
                        ),
                        **refs,
                    }
                )
            if len(enrolled) == 6:
                return site, day, enrolled, omitted
            omitted.append(
                [plate, "missing published native file at selected identification"]
            )
        return site, day, [], omitted

    def resumable(spec):
        (site, day), plates = spec
        key = hashlib.sha256(json.dumps(sorted(plates)).encode()).hexdigest()
        receipt = stage / "metadata" / f"eligible_{site}_{day}_{key[:16]}.json"
        if receipt.is_file():
            return json.loads(receipt.read_text())
        measurement = one(spec)
        protected_json(receipt, measurement)
        return measurement

    roster = []
    omissions = {}
    all_dates = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        complete = list(pool.map(resumable, sorted(by_day.items())))
    for site in SITES:
        eligible = sorted(
            [d for s, d, q, o in complete if s == site and q],
            key=lambda d: rank("date", str(site) + "/" + d),
        )
        cal = set(eligible[:4])
        all_dates[str(site)] = eligible
        if len(eligible) <= 4:
            raise ValueError(f"Too few actual preparation dates for source {site}")
        for s, d, records, omitted in complete:
            if s != site:
                continue
            omissions[f"{site}/{d}"] = omitted
            for row in records:
                roster.append(dict(row, role="calibration" if d in cal else "held"))
    seen = {(r["site"], r["plate"]) for r in roster}
    days = {(r["site"], r["group"]) for r in roster}
    if len(seen) != len(days) or any(r["plate"] in prior[r["site"]] for r in roster):
        raise ValueError("Physical plate reused")
    protected_json(stage / "source_roster.json", roster)
    protected_json(
        stage / "registration.json",
        {
            "source_roster_sha256": digest(stage / "source_roster.json"),
            "prior_plates": {str(k): sorted(v) for k, v in prior.items()},
            "eligible_dates": all_dates,
            "unavailable": omissions,
            "plate_table_sha256": digest(src / "plate.csv.gz"),
            "well_table_sha256": digest(src / "well.csv.gz"),
            "past_audit_sha256": digest(audit),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("stage", type=Path)
    p.add_argument("past_audit", type=Path)
    a = p.parse_args()
    register(a.previous, a.stage, a.past_audit)

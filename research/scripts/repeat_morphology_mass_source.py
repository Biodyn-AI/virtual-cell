"""Freeze the two original morphology/mass cohorts and their permitted enrollment."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from repeat_dry_mass_source import digest

HOURS = (0, 0.5, 1, 1.5, 2)
LIMIT = 64
FIELDS = [
    "track_id",
    "site",
    "date",
    "well",
    "field",
    "drug",
    "dose_uM",
    "role",
    "native_id",
    "origin_frame",
    "origin_hours",
    "decision_hours",
    *[f"{name}{i}" for i in range(5) for name in ("time", "mass", "area", "x", "y")],
]


def landmarks(t, cadence_minutes, targets):
    choices = []
    for h in targets:
        cut = int(np.searchsorted(t, h))
        possible = [i for i in (cut - 1, cut) if 0 <= i < len(t)]
        if not possible:
            return None
        dist = min(abs(t[i] - h) for i in possible)
        if dist > cadence_minutes / 120 + 1e-8:
            return None
        selected = min(i for i in possible if abs(t[i] - h) <= dist + 1e-8)
        if (selected and t[selected - 1] == t[selected]) or (
            selected + 1 < len(t) and t[selected + 1] == t[selected]
        ):
            return None
        choices.append(selected)
    return choices if len(set(choices)) == len(choices) else None


def original_roles(assays):
    earliest = {}
    for site, drug, date in assays:
        key = site, drug
        earliest[key] = min(date, earliest.get(key, date))
    cal = {(s, d) for (s, _), d in earliest.items()}
    return {(s, d): "calibration" if (s, d) in cal else "test" for s, _, d in assays}


def early_state(rows):
    a = np.asarray(rows)
    return a.shape == (5, 4) and np.isfinite(a).all() and (a[:, :2] > 0).all()


def hash_id(identifier):
    return hashlib.sha256(("F32|" + identifier).encode()).hexdigest()


def write_table(path, fields, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def stage_row(meta, native, origin_frame, origin_hours, times, measurements):
    if not early_state(measurements):
        return None
    row = {
        **meta,
        "native_id": native,
        "origin_frame": origin_frame,
        "origin_hours": origin_hours,
        "decision_hours": origin_hours + times[-1],
    }
    for i, (time, values) in enumerate(zip(times, measurements, strict=True)):
        row[f"time{i}"] = time
        row.update(
            {
                f"{k}{i}": v
                for k, v in zip(("mass", "area", "x", "y"), values, strict=True)
            }
        )
    return row


def selected(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["site"], r["date"], r["well"]].append(r)
    cap, totals = [], []
    for key, physical in sorted(by.items()):
        if len({r["track_id"] for r in physical}) != len(physical):
            raise ValueError("Duplicated eligible physical tracking identity")
        keep = sorted(physical, key=lambda r: hash_id(r["track_id"]))[:LIMIT]
        cap.extend(keep)
        totals.append(
            dict(zip(("site", "date", "well"), key, strict=True))
            | {"eligible": len(physical), "issued": len(keep)}
        )
    return cap, totals


def register(source, dest, protocol):
    yr = source / "York/source_registry.json"
    ut = source / "Utah/source_registry.json"
    york = json.loads(yr.read_text())
    utah = json.loads(ut.read_text())
    pub = json.loads((source / "source_metadata/Utah2022_Figshare.json").read_text())
    urls = {r["name"]: r["download_url"] for r in pub["files"]}
    jobs = {
        (v[0], Path(v[3]).stem): v
        for v in json.loads(
            (source / "source_metadata/York_nested_wells.json").read_text()
        )
    }
    studies = []
    for r in york["physical_files"]:
        if (
            r["line"] != "MDA-MB-231"
            or r["arm"] != "treated"
            or r["drug"] not in ("docetaxel", "doxorubicin")
            or float(r["dose_uM"]) <= 0
        ):
            continue
        physical = dict(r)
        physical.pop("role")
        physical.update(
            site="York", job=jobs[r["panel"], Path(r["path"]).name.split("__")[0]]
        )
        studies.append(physical)
    for r in utah["physical_recordings"]:
        drug = "doxorubicin" if r["panel"] == "A" else "docetaxel"
        physical = {
            k: r[k]
            for k in ("date", "panel", "source_file", "run", "source_md5", "headers")
        }
        physical.update(
            site="Utah", drug=drug, native_drug_id=6, url=urls[r["source_file"]]
        )
        studies.append(physical)
    roles = original_roles([(r["site"], r["drug"], r["date"]) for r in studies])
    for r in studies:
        r["role"] = roles[r["site"], r["date"]]
    report = {
        "family": 32,
        "time_zero": "first physical frame per source track",
        "early": HOURS,
        "target": 8,
        "maximum_per_well": LIMIT,
        "original_registry": {"York": digest(yr), "Utah": digest(ut)},
        "protocol_sha256": digest(protocol),
        "records": studies,
    }
    target = dest / "registry.json"
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if target.exists() and target.read_text() != payload:
        raise ValueError("Physical-source registry differs from frozen copy")
    target.write_text(payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("protocol", type=Path)
    a = p.parse_args()
    register(a.source, a.dest, a.protocol)

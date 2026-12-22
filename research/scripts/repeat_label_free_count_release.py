"""Decode registered human-cell reference measurements only after the joint forecasts are immutable."""

import argparse
import json
import urllib.parse
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from repeat_label_free_count_bank import BANKS
from repeat_label_free_count_issue import (
    SITES,
    digest,
    protected_json,
    selected_rows,
    verify_forecasts,
)
from repeat_label_free_count_projection import (
    Bangkok,
    nucleus_instances,
    range_access,
    sha,
    zipped_member,
)


def approve_release(stage):
    p = stage / "f47_joint_numeric_seal.json"
    joint = json.loads(p.read_text())
    if joint["source_roster"] != digest(stage / "source_roster.json"):
        raise ValueError("The physical registry changed after forecast")
    primary = joint["primary_bank"]
    required = {name + suffix for name in BANKS for suffix in ("", "_qualified")}
    if not required <= set(joint["nominees"]) or primary != "native":
        raise ValueError("Joint release lacks a registered matched comparison")
    for key, fingerprint in joint["files"].items():
        f = (stage / key).resolve()
        if not f.is_relative_to(stage.resolve()) or digest(f) != fingerprint:
            raise ValueError(f"Joint forecast dependency changed: {key}")
    for bank in sorted(required):
        if "stages/" + bank + "/seal.json" not in joint["files"]:
            raise ValueError(f"Missing nested seal for {bank}")
        for site in ("Wageningen",) if bank.endswith("_qualified") else SITES:
            qualifier = (
                stage / "wageningen_source_qualification.json"
                if bank.endswith("_qualified")
                else None
            )
            ids = [
                r["field"]
                for r in selected_rows(stage, site, qualifier)
                if r["role"] == "held"
            ]
            pred = stage / "stages" / bank / site / "forecasts.npz"
            if str(pred.relative_to(stage)) not in joint["files"]:
                raise ValueError(f"Whole roster missing from {bank}/{site}")
            verify_forecasts(pred, ids, joint["nominees"][bank])
    return digest(p)


def xml_reference_counts(members):
    if set(members) != {"reference", "reader1", "reader2"}:
        raise ValueError("Original expert or union reference missing")
    return {
        ("count" if k == "reference" else k): Bangkok.count(v)
        for k, v in members.items()
    }


def deposited_member(session, archive, url, size, name, spec):
    if not archive.is_file() or archive.stat().st_size != size:
        return zipped_member(session, url, size, name, spec)
    with zipfile.ZipFile(archive) as blob:
        info = blob.getinfo(name)
        if info.CRC != spec["crc32"] or info.file_size != spec["uncompressed"]:
            raise ValueError("Original local and remote ZIP disagree")
        return blob.read(info)


def decode(stage, sources, site, workers=2):
    seal = approve_release(stage)
    rows = [r for r in selected_rows(stage, site) if r["role"] == "held"]
    dest = stage / "source_release" / site
    dest.mkdir(parents=True, exist_ok=True)
    if site == "Seattle":
        couples = {
            r["id"]: r
            for r in json.loads(
                (sources / "allen_paired_physical_objects.json").read_text()
            )
        }
    elif site == "Bangkok":
        native = Bangkok(sources)
        archive = sources / "CTC_CCA_dataset.zip"
    else:
        spec = next(
            r
            for r in json.loads((sources / "wageningen_zenodo.json").read_text())[
                "files"
            ]
            if "THP1" in r["key"]
        )
        idx = {
            r["path"]: r
            for r in json.loads(
                (sources / "wageningen_physical_members.json").read_text()
            )
        }

    def one(row):
        name = row["field"]
        rec = dest / (name + ".json")
        if rec.exists():
            previous = json.loads(rec.read_text())
            if previous["joint_seal_sha256"] != seal or previous["field"] != name:
                raise ValueError("Conflicting physical release receipt")
            for k, checksum in previous["original"].items():
                if digest(dest / k) != checksum:
                    raise ValueError(f"Original held source changed at {k}")
            return
        counts = {}
        payloads = {}
        with requests.Session() as session:
            if site == "Seattle":
                obj = couples[name]["seg"]
                if obj["key"] != row["reference"]:
                    raise ValueError("Registered original segmentation differs")
                uri = "https://allencell.s3.amazonaws.com/" + urllib.parse.quote(
                    obj["key"]
                )
                volume = range_access(session, uri, obj["size"], obj["etag"])(
                    0, obj["size"] - 1
                )
                counts["count"] = nucleus_instances(volume)
                payloads[name + ".ome.tif"] = volume
            elif site == "Bangkok":
                raw = {
                    k: deposited_member(
                        session,
                        archive,
                        native.url,
                        native.size,
                        row[k],
                        native.members[row[k]],
                    )
                    for k in ("reference", "reader1", "reader2")
                }
                counts = xml_reference_counts(raw)
                payloads = {f"{name}.{k}.xml": v for k, v in raw.items()}
            else:
                ref = row["reference"]
                payloads[name + ".released.tif"] = deposited_member(
                    session,
                    sources / spec["key"],
                    spec["links"]["self"],
                    spec["size"],
                    ref,
                    idx[ref],
                )
        for filename, raw in payloads.items():
            pending = dest / (filename + ".pending")
            pending.write_bytes(raw)
            pending.replace(dest / filename)
        protected_json(
            rec,
            dict(
                field=name,
                site=site,
                group=row["group"],
                joint_seal_sha256=seal,
                original={k: sha(v) for k, v in payloads.items()},
                **counts,
            ),
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, rows))
    protected_json(
        dest / "physical_release.json",
        {
            "joint_seal_sha256": seal,
            "fields": {r["field"]: digest(dest / (r["field"] + ".json")) for r in rows},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("sources", type=Path)
    p.add_argument("site", choices=SITES)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    decode(a.stage, a.sources, a.site, a.workers)

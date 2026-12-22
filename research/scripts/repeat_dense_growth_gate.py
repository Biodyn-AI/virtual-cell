"""Freeze early physical membership and verify all predictions before releasing the three 72-hour sources."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

DIRECTORIES = ("Burnette", "London", "CoteAzur")
HOURS = (0, 12, 24, 36, 48)
KEYS = ("site", "plate", "line", "drug", "dose", "state")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def csv_output(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def group_id(row):
    values = [
        str(row.get(k, "")) if k != "dose" else format(float(row[k]), ".15g")
        for k in KEYS
    ]
    return (
        "f23-"
        + hashlib.sha256(
            json.dumps(values, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()[:20]
    )


def role(r):
    main = r["site"] == "London-PARP" or (
        r["site"] == "Vanderbilt-Burnette"
        and r["acquisition"] in ("screen3", "screen4")
    )
    if r["arm"] == "control":
        return "control" if main else "sensitivity_control"
    return "primary" if main else "sensitivity"


def prepare(stage):
    paths = []
    groups = defaultdict(list)
    physical = []
    for directory in DIRECTORIES:
        root = stage / directory
        registry = root / f"frozen_{directory}_source_registry.json"
        paths.append(registry)
        for name, digest in json.loads(registry.read_text())["files"].items():
            if sha(root / name) != digest:
                raise ValueError(f"{directory} source {name} has changed")
        for r in read(root / "early_five_clocks.csv"):
            r["state"] = r.get("state", "")
            r["group_id"] = group_id(r)
            r["role"] = role(r)
            r["eligible"] = int(all(r.get(f"count{h}", "") != "" for h in HOURS))
            physical.append(r)
            if r["eligible"]:
                groups[r["group_id"]].append(r)
    mask = [(r["group_id"], r["well"]) for r in physical]
    if len(mask) != len(set(mask)):
        raise ValueError("Duplicate original physical reading identifier")
    summary = []
    for gid, rows in sorted(
        groups.items(), key=lambda item: tuple(item[1][0].get(k, "") for k in KEYS)
    ):
        r = rows[0]
        g = {
            k: r[k]
            for k in ("group_id", *KEYS, "acquisition", "background", "arm", "role")
        }
        g["physical_members"] = len(rows)
        g.update(
            {f"count{h}": mean(float(row[f"count{h}"]) for row in rows) for h in HOURS}
        )
        summary.append(g)
    groups_path = stage / "target_groups.csv"
    members_path = stage / "early_physical.csv"
    csv_output(groups_path, summary)
    csv_output(members_path, physical)
    paths.extend([groups_path, members_path])
    roles = Counter((r["site"], r["role"]) for r in summary)
    registry = {
        "family": 23,
        "primary_sites": ["Vanderbilt-Burnette", "London-PARP"],
        "supplemental_site": "CoteAzur-DDR",
        "registered_group_ids": "sha256 of exact site,plate,line,drug,canonical dose,state (20 hex characters)",
        "clocks": list(HOURS),
        "horizon": 72,
        "n_physical_original": len(physical),
        "n_physical_eligible": sum(r["eligible"] for r in physical),
        "n_groups": len(summary),
        "group_roles": {
            s + "/" + role: cnt for (s, role), cnt in sorted(roles.items())
        },
        "denominator": "Use exactly the original physical technical wells or field columns with all five early clocks. One of three technical readings in London's third biological replicate for total treated PEO1 lacks hour 48. Its native later count remains in the physical output but is excluded from all paired numerical evaluations. Record any further missing at 72h without imputation.",
        "frozen_files": {str(p.relative_to(stage)): sha(p) for p in paths},
    }
    dest = stage / "frozen_source_registry.json"
    payload = json.dumps(registry, indent=2, sort_keys=True) + "\n"
    if dest.exists() and dest.read_text() != payload:
        raise ValueError("Frozen membership has changed")
    dest.write_text(payload)


def check_bank(bank, ids, nominee):
    got = bank["group_id"].tolist()
    names = bank["names"].tolist()
    if len(got) != len(set(got)) or set(got) != set(ids) or len(ids) != len(set(ids)):
        raise ValueError("Incomplete or repeated target group")
    if len(names) < 2 or len(set(names)) != len(names) or nominee not in names:
        raise ValueError("Missing or repeated method")
    for field in ("values", "counts"):
        matrix = bank[field]
        if matrix.shape != (len(names), len(got)) or not np.isfinite(matrix).all():
            raise ValueError("Nonfinite or incomplete bank")
        if field == "counts" and (matrix < 0).any():
            raise ValueError("Negative predicted count")


def release(stage, run):
    import repeat_dense_growth_burnette as burnette
    import repeat_dense_growth_cote as cote
    import repeat_dense_growth_london as london

    sealpath = run / "f23_joint_numeric_seal.json"
    seal = json.loads(sealpath.read_text())
    registry = stage / "frozen_source_registry.json"
    original = json.loads(registry.read_text())
    if (
        sha(registry) != seal["source_registry_sha256"]
        or sha(stage / "target_groups.csv") != seal["target_groups_sha256"]
    ):
        raise ValueError("Frozen source registry mismatch")
    for registry_path, files in [
        (stage, original["frozen_files"]),
        (run, seal["files"]),
    ]:
        for name, digest in files.items():
            path = (registry_path / name).resolve()
            if not path.is_relative_to(registry_path.resolve()) or sha(path) != digest:
                raise ValueError(f"Frozen file changed {name}")
    for directory in DIRECTORIES:
        root = stage / directory
        files = json.loads(
            (root / f"frozen_{directory}_source_registry.json").read_text()
        )["files"]
        for name, digest in files.items():
            if sha(root / name) != digest:
                raise ValueError(f"Raw acquisition changed {name}")
    roster = read(stage / "target_groups.csv")
    if seal["forecast"] not in seal["files"]:
        raise ValueError("Numerical predictions not pinned")
    with np.load(run / seal["forecast"], allow_pickle=False) as bank:
        check_bank(bank, [r["group_id"] for r in roster], seal["nominee"])
    physical = read(stage / "early_physical.csv")
    metadata = {(r["group_id"], r["well"]): r for r in physical}
    original_rows = (
        # Keep each original well through its already registered 12-hour row.
        # An acquisition taken 32 minutes after hour 72 cannot fill an exact target.
        burnette.original(stage / "Burnette", {12, 72})
        + london.original(stage / "London", (72,))
        + cote.original(stage / "CoteAzur", (72,))[0]
    )
    outputs = []
    seen = set()
    for r in original_rows:
        identity = (group_id(r), r["well"])
        if identity in seen or identity not in metadata:
            raise ValueError("Unknown or duplicate physical record")
        seen.add(identity)
        early = metadata[identity]
        out = {
            k: early[k]
            for k in (
                "group_id",
                *KEYS,
                "acquisition",
                "well",
                "arm",
                "role",
                "eligible",
            )
        }
        out["source_clock72"] = "acquired" if "count72" in r else "not_acquired"
        out["count72"] = r.get("count72")
        out["star72"] = r.get("star72", "")
        outputs.append(out)
    if seen != set(metadata):
        raise ValueError("Missing original physical record")
    path = stage / "late_nuclear_counts.csv"
    csv_output(path, outputs)
    report = {
        "family": 23,
        "joint_forecast_sha256": sha(sealpath),
        "source_registry_sha256": sha(registry),
        "late_physical_sha256": sha(path),
        "physical_records": len(outputs),
        "available_on_matched_early": sum(
            r["eligible"] == "1" and r["count72"] is not None for r in outputs
        ),
    }
    (stage / "f23_physical_release.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("--release", type=Path)
    a = p.parse_args()
    if a.release:
        release(a.stage, a.release)
    else:
        prepare(a.stage)

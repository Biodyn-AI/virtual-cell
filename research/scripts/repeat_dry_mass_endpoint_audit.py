"""Re-read released four-hour targets from the York and Utah publishers on an independent host."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path

from repeat_dry_mass_archive_audit import audit_original
from repeat_dry_mass_utah_remote import fetch_remote, point_signature, summarized


def york_field(stream, origins):
    reader = csv.reader(stream)
    next(reader)
    headers = next(reader)
    time_col, id_col, mass_col = [
        headers.index(k) for k in ("Frame", "Tracking ID", "Dry Mass (pg)")
    ]
    starts, available_frames, captured = {}, set(), {}
    for row in reader:
        cell, frame = row[id_col].strip(), int(row[time_col])
        available_frames.add(frame)
        if cell in origins:
            starts[cell] = min(frame, starts.get(cell, frame))
            if frame == origins[cell] + 40:
                if cell in captured:
                    raise ValueError(f"Duplicate original target {cell}")
                value = float(row[mass_col].strip() or "nan")
                captured[cell] = value if math.isfinite(value) and value > 0 else None
    if starts != origins:
        raise ValueError(
            "A source tracking ID or its native origin differs from the frozen roster"
        )
    audited = {}
    for cell, first in origins.items():
        value = captured.get(cell)
        status = "observed" if value is not None else "no_same_track_at_4h"
        if cell in captured and value is None:
            status = "nonpositive_or_missing_mass"
        target = first + 40
        audited[cell] = [
            value,
            status,
            int(target in available_frames),
            int(target > max(available_frames)),
        ]
    return audited


def canonical(values):
    return hashlib.sha256(
        json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def csv_rows(path):
    with path.open() as stream:
        yield from csv.DictReader(stream)


def save_ticket(path, record):
    with gzip.open(path, "wt") as stream:
        json.dump(record, stream, separators=(",", ":"))


def prepare(source, seal, arm, expected, destination):
    # A portable ticket can exist only after the original physical outcome and the
    # two complete numerical forecast surfaces have both been authenticated.
    from repeat_dry_mass_joint_source import audit
    from repeat_dry_mass_source import digest

    joint = audit(source, seal, arm, expected)
    destination.mkdir(parents=True, exist_ok=True)
    york = source / "York"
    frozen = json.loads((york / "source_registry.json").read_text())
    released = json.loads((york / f"{arm}_release.json").read_text())
    outcomes = york / f"{arm}_held_outcomes.csv"
    if released["joint_seal_sha256"] != expected or released["future_sha256"] != digest(
        outcomes
    ):
        raise ValueError("Official York source release changed")
    ticket = {"release": joint, "outcomes_sha256": digest(outcomes), "wells": []}
    early = {
        r["track_id"]: int(r["origin_frame"])
        for r in csv_rows(york / "early.csv")
        if r["role"] == "test" and r["arm"] == arm
    }
    truth = {r["track_id"]: r for r in csv_rows(outcomes)}
    censor = {r["track_id"]: r for r in csv_rows(york / f"{arm}_censoring.csv")}
    if set(early) != set(truth) or set(early) != set(censor):
        raise ValueError("York release failed to preserve the original eligible tracks")
    lookup = {
        (row[0], Path(row[3]).stem): row
        for row in json.loads(
            (source / "source_metadata/York_nested_wells.json").read_text()
        )
    }
    for field in frozen["physical_files"]:
        if field["role"] != "test" or field["arm"] != arm:
            continue
        prefix = "/".join(field[k] for k in ("acquisition", "line", "field")) + "/"
        origins = {
            k.removeprefix(prefix): v for k, v in early.items() if k.startswith(prefix)
        }
        targets = {}
        for cell in origins:
            row, flags = truth[prefix + cell], censor[prefix + cell]
            targets[cell] = [
                float(row["mass_at_4h"]) if row["mass_at_4h"] else None,
                row["status"],
                int(flags["field_recorded_at_target"]),
                int(flags["target_after_last_field_frame"]),
            ]
        job = lookup[field["panel"], Path(field["path"]).name.split("__")[0]]
        ticket["wells"].append(
            {
                "original": field,
                "job": job,
                "origins": origins,
                "expected": canonical(targets),
            }
        )
    save_ticket(destination / f"York_{arm}.json.gz", ticket)
    if arm == "treated":
        return
    utah = source / "Utah"
    released = json.loads((utah / "physical_release.json").read_text())
    targets_path = utah / "held_outcomes.csv"
    if released["joint_seal_sha256"] != expected or released["future_sha256"] != digest(
        targets_path
    ):
        raise ValueError("Original Utah source release changed")
    targets = {r["track_id"]: r["mass_at_4h"] for r in csv_rows(targets_path)}
    pub = json.loads((source / "source_metadata/Utah2022_Figshare.json").read_text())
    used = set()
    for panel in json.loads((utah / "source_registry.json").read_text())[
        "physical_recordings"
    ]:
        if panel["role"] != "test":
            continue
        stem = Path(panel["source_file"]).stem
        field_signatures = {}
        for row in csv_rows(utah / "plates" / stem / "early.csv"):
            track = row["track_id"]
            used.add(track)
            loc, cell = int(row["native_location"]), int(row["native_track"])
            field_signatures[loc, cell] = point_signature(
                loc,
                cell,
                int(row["origin_frame"]),
                2 if row["background"] == "DMSO" else 1,
                [float(row[f"time{i}"]) for i in range(5)],
                [float(row[f"mass{i}"]) for i in range(5)],
                float(targets[track]) if targets[track] else None,
            )
        with gzip.open(utah / "remote_replay" / f"{stem}.json.gz", "rt") as stream:
            layout = json.load(stream)
        original = next(
            row for row in pub["files"] if row["name"] == panel["source_file"]
        )
        ticket = {
            "release": joint,
            "outcomes_sha256": released["future_sha256"],
            "layout": layout,
            "url": original["download_url"],
            "expected": summarized(field_signatures),
        }
        save_ticket(destination / f"{stem}.json.gz", ticket)
    if used != set(targets):
        raise ValueError("Utah plates fail to reconstruct the issued outcome roster")


def remote(ticket):
    with gzip.open(ticket, "rt") as stream:
        payload = json.load(stream)
    output = {
        "release": payload["release"],
        "outcomes_sha256": payload["outcomes_sha256"],
    }
    if "wells" in payload:
        original_reviews = []
        counts = Counter()
        for field in payload["wells"]:
            src, job = field["original"], field["job"]
            # The largest numerical CSV is 30 MiB. Keep a single file in RAM and
            # verify its producer CRC and original SHA before converting any values.
            with io.BytesIO() as raw:
                audit_original(job, {(job[0], Path(job[3]).stem): src}, copy_to=raw)
                raw.seek(0)
                observed = york_field(
                    io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""),
                    field["origins"],
                )
            sig = canonical(observed)
            if sig != field["expected"]:
                raise ValueError(
                    f"Original York measurements disagree for {src['path']}"
                )
            counts.update(v[1] for v in observed.values())
            original_reviews.append(
                {
                    "file": src["path"],
                    "numerical_sha256": sig,
                    "eligible": len(observed),
                }
            )
        output.update(verified_wells=original_reviews, statuses=counts)
    else:
        # The independent low-level reader reconstructs IDs, clocks, five early
        # values and, now authorized, four-hour observations for this exact plate.
        rebuilt = fetch_remote(payload["layout"], payload["url"], calibration=True)
        if rebuilt != payload["expected"]:
            raise ValueError(
                f"Original Utah optical measurements disagree on {payload['layout']['file']}"
            )
        output.update(plate=payload["layout"]["file"], verified=rebuilt)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("seal", type=Path)
    prep.add_argument("arm", choices=("treated", "untreated"))
    prep.add_argument("sha256")
    prep.add_argument("destination", type=Path)
    run = sub.add_parser("remote")
    run.add_argument("ticket", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source, args.seal, args.arm, args.sha256, args.destination)
    else:
        print(json.dumps(remote(args.ticket), indent=2))

"""Measure all pre-enrolled nuclear fields, preserving image identity and every detected center."""

import argparse
import csv
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
from repeat_three_clock_stardist import detect, model


def enrolled(record):
    return {r["hour"] for r in record["clocks"] if r["covered"]} == {0, 12, 24, 36}


def inputs(folder):
    roster = json.loads((folder / "metadata_roster.json").read_text())
    out = []
    for field in sorted(roster, key=lambda r: (r["date"], r["field"])):
        path = (
            folder
            / "fields"
            / (field["date"] + "_" + field["field"])
            / "early_source.json"
        )
        record = json.loads(path.read_text())
        if field["url"] != record["url"]:
            raise ValueError("The original physical field changed")
        if enrolled(record):
            out.append(record)
    return out


def validate_records(records, expected, late):
    records = sorted(records, key=lambda r: (r["date"], r["field"]))
    if [(r["date"], r["field"]) for r in records] != sorted(expected):
        raise ValueError("Missing or repeated nucleus field")
    for record in records:
        if [c["hour"] for c in record["clocks"]] != ([36] if late else [0, 12, 24]):
            raise ValueError("Different original clock was used")
        if any(c["count"] != len(c["points_yx"]) for c in record["clocks"]):
            raise ValueError("Every counted nucleus requires its center")
    return records


def measure(stage, folder, shard, total, late, partition=None):
    if late:
        from repeat_three_clock_release import verify

        verify(stage, folder.parent)
    public = folder / "public_reader"
    checks = json.loads((public / "independent_check.json").read_text())
    if not checks["accepted"]:
        raise ValueError(
            "The public segmenter did not pass its independent image check"
        )
    choice = json.loads((public / "frozen_choice.json").read_text())["choice"]
    tag = "held" if late else "early"
    target = public / f"{tag}_shard_{shard+1}_of_{total}.jsonl"
    preserved = target
    if partition is not None:
        target = target.with_name(
            target.stem + f"_partition_{partition}" + target.suffix
        )
    complete = {}
    for path in dict.fromkeys((preserved, target)):
        if path.exists():
            for ln in path.read_text().splitlines():
                if ln:
                    r = json.loads(ln)
                    complete[(r["date"], r["field"])] = r
    roster = inputs(folder)
    network = model(folder)
    with target.open("a") as out:
        issued = roster[shard::total]
        if partition is not None:
            issued = issued[partition::2]
        for record in issued:
            d, f = record["date"], record["field"]
            if (d, f) in complete:
                continue
            frames = []
            directory = folder / "fields" / (d + "_" + f)
            if late:
                slots = json.loads((directory / "held_source.json").read_text())[
                    "clocks"
                ]
            else:
                slots = record["clocks"]
            for slot in slots:
                h = slot["hour"]
                if (h == 36) != late:
                    continue
                raw = zlib.decompress((directory / f"hour_{h:02d}.zlib").read_bytes())
                if hashlib.sha256(raw).hexdigest() != slot["sha256"]:
                    raise ValueError("Source frame failed recovery checksum")
                image = np.frombuffer(raw, np.uint8).reshape(
                    (slot["height"], slot["width"])
                )
                centers = detect(network, image, choice["scale"], choice["quantile"])
                frames.append(
                    {
                        "hour": h,
                        "count": len(centers),
                        "points_yx": centers.tolist(),
                        "image_sha256": slot["sha256"],
                    }
                )
            out.write(
                json.dumps(
                    {"date": d, "field": f, "clocks": frames}, separators=(",", ":")
                )
                + "\n"
            )
            out.flush()
            print(d, f, [v["count"] for v in frames], flush=True)


def combine(stage, folder, total, late):
    public = folder / "public_reader"
    tag = "held" if late else "early"
    records = []
    for i in range(total):
        path = public / f"{tag}_shard_{i+1}_of_{total}.jsonl"
        schedules = [path, *sorted(public.glob(path.stem + "_partition_*.jsonl"))]
        for schedule in schedules:
            records.extend(json.loads(s) for s in schedule.read_text().splitlines())
    roster = inputs(folder)
    expected = [(r["date"], r["field"]) for r in roster]
    records = validate_records(records, expected, late)
    name = "munich_held" if late else "munich"
    with (stage / "receiving" / (name + ".csv")).open("w") as stream:
        clocks = [36] if late else [0, 12, 24]
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "group_id",
                "date",
                "line",
                "field",
                "role",
                *["count" + str(h) for h in clocks],
            ],
        )
        writer.writeheader()
        for r in records:
            date, field = r["date"], r["field"]
            writer.writerow(
                {
                    "group_id": json.dumps(
                        ["Munich", date, field], separators=(",", ":")
                    ),
                    "date": date,
                    "line": "MDA-MB-231",
                    "field": field,
                    "role": "untreated" if date == "20211124" else "DMSO",
                    **{"count" + str(v["hour"]): v["count"] for v in r["clocks"]},
                }
            )
    print(len(records), "physical fields", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("action", choices=("measure", "combine"))
    cli.add_argument("--total", type=int, required=True)
    cli.add_argument("--shard", type=int, default=0)
    cli.add_argument("--partition", type=int, choices=(0, 1))
    cli.add_argument("--late", action="store_true")
    p = cli.parse_args()
    if p.action == "measure":
        measure(p.stage, p.folder, p.shard, p.total, p.late, p.partition)
    else:
        combine(p.stage, p.folder, p.total, p.late)

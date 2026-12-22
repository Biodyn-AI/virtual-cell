"""Issue and verify all registered Cellpose3 instance observations for the two JUMP laboratories."""

import argparse
import json
from pathlib import Path

from repeat_label_free_count_bank import SCALES, WEIGHTS, read_stream
from repeat_label_free_count_issue import digest, protected_json


def order(stage):
    p = stage / "source_roster.json"
    if (
        digest(p)
        != json.loads((stage / "registration.json").read_text())["source_roster_sha256"]
    ):
        raise ValueError("Unregistered source roster")
    return [r["id"] for r in json.loads(p.read_text())]


def merge(stage):
    keys = order(stage)
    seen = {rid: {} for rid in keys}
    hashes = {}
    streams = {}
    for weight in WEIGHTS:
        for scale in SCALES:
            p = stage / "native_streams" / f"{weight}_d{scale}.jsonl"
            native = read_stream(p, weight, scale)
            if set(native) != set(keys):
                raise ValueError("Incomplete native counting method")
            streams[p.name] = digest(p)
            for rid, r in native.items():
                if (
                    hashes.setdefault(rid, r["image_sha256"]) != r["image_sha256"]
                    or seen[rid].keys() & r["features"].keys()
                ):
                    raise ValueError("Duplicate or incompatible native field result")
                seen[rid].update(r["features"])
    root = stage / "native_complete"
    root.mkdir(exist_ok=True)
    for rid in keys:
        src = stage / "physical" / rid / "projected.json"
        if json.loads(src.read_text())["pixels_sha256"] != hashes[rid]:
            raise ValueError("Instance reader did not use registered JUMP pixels")
        f = root / (rid + ".json")
        f.parent.mkdir(exist_ok=True, parents=True)
        protected_json(
            f, {"id": rid, "image_sha256": hashes[rid], "features": seen[rid]}
        )
    protected_json(
        root / "seal.json",
        {
            "sources": streams,
            "fields": len(keys),
            "feature_names": sorted(seen[keys[0]]),
            "source_roster_sha256": digest(stage / "source_roster.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jump", type=Path)
    p.add_argument("action", choices=["order", "merge"])
    p.add_argument("--weight", choices=WEIGHTS)
    p.add_argument("--scale", type=int, choices=SCALES)
    a = p.parse_args()
    if a.action == "merge":
        merge(a.jump)
    else:
        done = read_stream(
            a.jump / "native_streams" / f"{a.weight}_d{a.scale}.jsonl",
            a.weight,
            a.scale,
        )
        for rid in order(a.jump):
            if rid not in done:
                print(rid)

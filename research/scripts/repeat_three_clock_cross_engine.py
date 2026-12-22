"""Reconcile independently executed nuclear detectors on identical, hashed microscope planes."""

import argparse
import json
from pathlib import Path


def index(records):
    frames = {}
    for field in records:
        for clock in field["clocks"]:
            key = field["date"], field["field"], clock["hour"]
            if key in frames:
                raise ValueError(f"duplicate physical image {key}")
            centers = sorted(tuple(point) for point in clock["points_yx"])
            if len(centers) != clock["count"] or len(set(centers)) != len(centers):
                raise ValueError(f"invalid center count in {key}")
            frames[key] = clock["image_sha256"], centers
    return frames


def compare(native, independent):
    baseline, check = index(native), index(independent)
    mismatches = []
    count_errors = []
    native_centers = 0
    common_centers = 0
    for key, (digest, centers) in check.items():
        if key not in baseline or digest != baseline[key][0]:
            raise ValueError(f"Missing native source or different pixel digest at {key}")
        reference = baseline[key][1]
        if centers != reference:
            mismatches.append(list(key))
        count_errors.append(abs(len(reference) - len(centers)))
        native_centers += len(reference)
        common_centers += len(set(reference).intersection(centers))
    if not count_errors:
        raise ValueError("The independent review contains no images")
    return {
        "images": len(check), "native_centers": native_centers,
        "identical_centers": common_centers,
        "matching_center_sets": len(check) - len(mismatches),
        "matching_counts": count_errors.count(0),
        "largest_count_disagreement": max(count_errors), "different_center_sets": mismatches,
    }


def file_records(paths):
    for path in paths:
        with path.open() as stream:
            for row in stream:
                yield json.loads(row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("public_reader", type=Path)
    cli.add_argument("--late", action="store_true")
    args = cli.parse_args()
    folder = args.public_reader
    tag = "held" if args.late else "early"
    official = sorted(folder.glob(f"{tag}_shard_*.jsonl"))
    remote = sorted(folder.glob(f"linux_{tag}_shard_*.jsonl"))
    review = compare(file_records(official), file_records(remote))
    (folder / f"{tag}_independent_centers.json").write_text(json.dumps(review, indent=2) + "\n")

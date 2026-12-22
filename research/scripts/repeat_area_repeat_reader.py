"""Evaluate the frozen replacement phase reader against the two independent project annotations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from repeat_area_measure import quality


def two_readers(primary, second, predicted, weights):
    primary, second, predicted, weights = map(
        np.asarray, (primary, second, predicted, weights)
    )
    if (
        primary.shape != second.shape
        or primary.shape != predicted.shape
        or primary.shape != weights.shape
        or not np.isin([primary, second], [-1, 0, 1]).all()
    ):
        raise ValueError(
            "Both original masked visual judgments must cover the identical registered points"
        )
    known = (primary >= 0) & (second >= 0)
    first, other = quality(primary, predicted, weights), quality(
        second, predicted, weights
    )
    return {
        "first": first,
        "second": other,
        "joint_classifiable": int(known.sum()),
        "agreement_on_joint_classifiable": (
            float((primary[known] == second[known]).mean()) if known.any() else None
        ),
        "raw_agreement": float((primary == second).mean()),
        "accepted": bool(first["accepted"] and other["accepted"]),
    }


def review(folder):
    root = folder / "area_annotations/independent_repeat"
    files = [
        root / key
        for key in ("sample.sealed.json", "observer.json", "second_observer.json")
    ]
    points, first, second = [json.loads(p.read_bytes()) for p in files]
    if (
        len(points) != 144
        or len(first["labels"]) != 144
        or len(second["labels"]) != 144
    ):
        raise ValueError("The complete paired acquisition set is required")
    evidence = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    counts = {}
    for method in ("cyto3_45", "cyto3_30"):
        masks = {}
        for src in {r["source"] for r in points}:
            path = folder / "mask" / (src + "__" + method + ".npz")
            evidence[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path) as bank:
                masks[src] = bank["mask"]
        values = [bool(masks[r["source"]][r["y"], r["x"]]) for r in points]
        counts[method] = two_readers(
            first["labels"], second["labels"], values, [r["weight"] for r in points]
        )
        counts[method]["complete_frame_area"] = {
            src: float(mask.mean()) for src, mask in sorted(masks.items())
        }
    result = {
        "registered": "cyto3_45",
        "accepted": counts["cyto3_45"]["accepted"],
        "methods": counts,
        "evidence": evidence,
        "scope": "Two independent assistant readings on new early fields, with each point selected independently of the models. The alternate diameter 30 is secondary.",
    }
    (folder / "repeat_measurement_acceptance.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    rec = review(cli.parse_args().folder)
    print(rec["registered"], rec["accepted"])

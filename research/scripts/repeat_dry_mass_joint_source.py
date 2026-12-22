"""Verify both physical rosters and the authorized clock-aware forecast before any outcome release."""

import argparse
import csv
import json
from pathlib import Path

from repeat_dry_mass_gate import require_chronological_receipt, validate_banks
from repeat_dry_mass_source import digest


def roster(early_path, arm=None):
    selected = set()
    with early_path.open() as stream:
        for record in csv.DictReader(stream):
            if record["role"] != "test" or (arm is not None and record["arm"] != arm):
                continue
            track = record["track_id"]
            if track in selected:
                raise ValueError(f"Duplicate enrolled track in physical source {track}")
            selected.add(track)
    return selected


def audit(source, seal_path, arm, expected_seal_sha256):
    other = "Utah" if arm == "untreated" else "Brno"
    require_chronological_receipt(seal_path, arm, other)
    if digest(seal_path) != expected_seal_sha256:
        raise ValueError("The authorized joint forecast receipt differs")
    york_reg = source / "York/source_registry.json"
    if other == "Utah":
        other_reg = source / "Utah/source_registry.json"
        other_early = source / "Utah/early.csv"
    else:
        other_reg = seal_path.parent / "brno/source/native_features/registry.json"
        other_early = seal_path.parent / "brno/tables/early.csv"
    source_hashes = {"York": digest(york_reg), other: digest(other_reg)}
    original = roster(source / "York/early.csv", arm)
    companion = roster(other_early)
    validate_banks(seal_path, other, original, companion, source_hashes)
    return {
        "joint_seal_sha256": expected_seal_sha256,
        "enrolled": {"York": len(original), other: len(companion)},
        "source_registry_sha256": source_hashes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("seal", type=Path)
    parser.add_argument("arm", choices=("treated", "untreated"))
    parser.add_argument("expected_seal_sha256")
    args = parser.parse_args()
    print(
        json.dumps(
            audit(args.source, args.seal, args.arm, args.expected_seal_sha256), indent=2
        )
    )

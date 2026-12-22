"""Release one prespecified York arm after both participating laboratories freeze numeric forecasts."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from repeat_dry_mass_source import digest, write_csv


def validate_banks(
    seal_path, other_site, york_roster, other_roster=None, source_digests=None
):
    seal = json.loads(seal_path.read_text())
    banks = seal["forecast_banks_sha256"]
    if set(banks) != {"York", other_site}:
        raise ValueError("Both original laboratory banks are required")
    if source_digests is not None:
        pinned = seal["source_registry_sha256"]
        if set(pinned) != {"York", other_site} or any(
            len(str(v)) != 64 for v in pinned.values()
        ):
            raise ValueError(
                "Both original laboratory source registries must be frozen"
            )
        if any(pinned.get(site) != value for site, value in source_digests.items()):
            raise ValueError("A source registry differs from the joint numeric seal")
    nominee = seal["nominee"]
    for site, (relative, expected_sha) in banks.items():
        path = (seal_path.parent / relative).resolve()
        if (
            not path.is_relative_to(seal_path.parent.resolve())
            or digest(path) != expected_sha
        ):
            raise ValueError(f"{site} forecast checksum mismatch")
        with np.load(path, allow_pickle=False) as bank:
            ids, methods = bank["ids"].astype(str), bank["names"].astype(str)
            if (
                ids.ndim != 1
                or methods.ndim != 1
                or len(ids) != len(set(ids))
                or len(methods) != len(set(methods))
            ):
                raise ValueError(f"{site} prediction identifiers must be unique")
            if not len(ids) or nominee not in methods or len(methods) < 2:
                raise ValueError(f"{site} prediction surface incomplete")
            for key in ["values", "late_mass_pg"]:
                values = bank[key]
                if (
                    values.shape != (len(ids), len(methods))
                    or not np.isfinite(values).all()
                ):
                    raise ValueError(
                        f"{site}/{key} must cover all tracks and predictors"
                    )
                if key == "late_mass_pg" and np.any(values <= 0):
                    raise ValueError(f"{site} has nonpositive predicted mass")
            expected_ids = york_roster if site == "York" else other_roster
            if expected_ids is not None and set(ids) != expected_ids:
                raise ValueError(
                    f"{site} numeric bank differs from the original held arm roster"
                )


def require_chronological_receipt(seal_path, arm, other_site):
    allowed = {
        ("treated", "Brno"): "2026-12-07-repeat-dry-mass-treated-chronological",
        ("untreated", "Utah"): "2026-12-07-repeat-dry-mass-growth",
    }
    if seal_path.name != "joint_seal.json" or seal_path.parent.name != allowed.get(
        (arm, other_site)
    ):
        raise ValueError(
            "This release requires the prespecified chronological two-laboratory receipt"
        )


def release(source, seal_path, arm, other_site):
    require_chronological_receipt(seal_path, arm, other_site)
    york = source / "York"
    frozen = json.loads((york / "source_registry.json").read_text())
    for name in ["calibration", "early"]:
        if digest(york / f"{name}.csv") != frozen[f"{name}_sha256"]:
            raise ValueError(f"Original {name} CSV changed")
    with (york / "early.csv").open() as stream:
        all_early = list(csv.DictReader(stream))
    eligible = {
        r["track_id"]: r for r in all_early if r["role"] == "test" and r["arm"] == arm
    }
    roles = defaultdict(set)
    for row in all_early:
        roles[row["acquisition"]].add(row["role"])
    if any(len(values) != 1 for values in roles.values()):
        raise ValueError("A physical acquisition straddles the calibration split")
    validate_banks(
        seal_path,
        other_site,
        set(eligible),
        source_digests={"York": digest(york / "source_registry.json")},
    )

    # Decode just the target of an enrolled ID in the joint numeric bank. A track
    # that never reaches four hours still gets an explicit missing outcome row.
    late = {}
    observations = {}
    censoring = {}
    for physical in frozen["physical_files"]:
        if physical["role"] != "test" or physical["arm"] != arm:
            continue
        path = source / physical["path"]
        if digest(path) != physical["source_sha256"]:
            raise ValueError(f"Original physical measurements changed {path.name}")
        prefix = "/".join(physical[k] for k in ("acquisition", "line", "field")) + "/"
        group = {
            track.removeprefix(prefix): row
            for track, row in eligible.items()
            if track.startswith(prefix)
        }
        frame_set, first, last, lineage = set(), {}, {}, {}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            next(csv.reader(stream))
            for point in csv.DictReader(stream):
                native_id = point["Tracking ID"].strip()
                frame = int(point["Frame"])
                frame_set.add(frame)
                first.setdefault(native_id, frame)
                last[native_id] = frame
                lineage.setdefault(native_id, point["Lineage ID"].strip())
                if native_id not in group:
                    continue
                row = group[native_id]
                if int(point["Frame"]) != int(row["origin_frame"]) + 40:
                    continue
                track = row["track_id"]
                if track in observations:
                    raise ValueError(f"Multiple target measurements for {track}")
                observations[track] = True
                if (
                    point["Lineage ID"].strip()
                    and point["Lineage ID"].strip() != row["lineage"]
                ):
                    raise ValueError(f"Changed lineage at target {track}")
                raw_mass = point["Dry Mass (pg)"].strip()
                mass = float(raw_mass) if raw_mass else float("nan")
                if np.isfinite(mass) and mass > 0:
                    late[track] = mass
        births = defaultdict(int)
        for cell, birth in first.items():
            if lineage[cell]:
                births[lineage[cell], birth] += 1
        for native_id, row in group.items():
            target = int(row["origin_frame"]) + 40
            same_lineage_starts = (
                sum(
                    births[lineage[native_id], k]
                    for k in (last[native_id], last[native_id] + 1)
                )
                if lineage[native_id]
                else ""
            )
            censoring[row["track_id"]] = (
                int(target in frame_set),
                int(target > max(frame_set)),
                same_lineage_starts,
            )
    records = []
    for track in sorted(eligible):
        reason = (
            "observed"
            if track in late
            else (
                "nonpositive_or_missing_mass"
                if track in observations
                else "no_same_track_at_4h"
            )
        )
        records.append(
            {
                "track_id": track,
                "observed": int(track in late),
                "mass_at_4h": late.get(track, ""),
                "status": reason,
            }
        )
    write_csv(
        york / f"{arm}_censoring.csv",
        [
            "track_id",
            "field_recorded_at_target",
            "target_after_last_field_frame",
            "same_lineage_starts_around_track_end",
        ],
        [
            dict(
                zip(
                    [
                        "track_id",
                        "field_recorded_at_target",
                        "target_after_last_field_frame",
                        "same_lineage_starts_around_track_end",
                    ],
                    [track, *censoring[track]],
                )
            )
            for track in sorted(eligible)
        ],
    )
    output = york / f"{arm}_held_outcomes.csv"
    write_csv(output, ["track_id", "observed", "mass_at_4h", "status"], records)
    receipt = {
        "arm": arm,
        "other_site": other_site,
        "eligible": len(eligible),
        "measured": len(late),
        "original_registry_sha256": digest(york / "source_registry.json"),
        "joint_seal_sha256": digest(seal_path),
        "future_sha256": digest(output),
    }
    (york / f"{arm}_release.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("joint_seal", type=Path)
    parser.add_argument("arm", choices=("treated", "untreated"))
    parser.add_argument("other_site")
    args = parser.parse_args()
    release(args.source, args.joint_seal, args.arm, args.other_site)

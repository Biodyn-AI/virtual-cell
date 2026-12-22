"""Build per-cell decisions from the masked nuclear fluorescence observations."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from repeat_erk_pulse_source import PRE, digest


def reserve_response(pulses, levels, half, recovery_minutes):
    """Available response recovers exponentially between recorded pulses."""
    available = 1.0
    output = {}
    previous = None
    for minute, level in zip(pulses, levels, strict=True):
        if previous is not None:
            available = 1.0 - (1.0 - available) * np.exp(
                -(minute - previous) / recovery_minutes
            )
        activated = available * level / (half + level)
        output[minute] = activated
        available -= activated
        previous = minute
    return output


def event_table(source, info, field, shift=0):
    pulses = info["pulses"]
    levels = np.asarray(info["levels"], float)
    if (
        len(levels) != len(pulses)
        or not np.isfinite(levels).all()
        or np.any(levels <= 0)
    ):
        raise ValueError("Invalid recorded stimulus levels")
    scaled = levels / np.median(levels)
    rank = {v: (i + 0.5) / len(set(levels)) for i, v in enumerate(sorted(set(levels)))}
    reserve = {
        (k, t): reserve_response(pulses, scaled, k, t)
        for k in (0.25, 1.0, 4.0)
        for t in (5, 15, 30)
    }
    by_clock = source.pivot(index="track", columns="minute", values="nucleus")
    track_ids = by_clock.index.to_numpy()
    history = defaultdict(list)
    rows = []
    for role, eligible in (
        ("calibration", info["events"]["calibration"]),
        ("held", info["events"]["held"]),
    ):
        for pulse in eligible:
            i = pulses.index(pulse)
            center = pulse + shift
            previous = by_clock.reindex(columns=[center + d for d in PRE]).to_numpy(
                float
            )
            valid = np.isfinite(previous).all(axis=1) & (previous > 0).all(axis=1)
            if not np.any(valid):
                continue
            target = np.full(len(track_ids), np.nan)
            if role == "calibration":
                # Held reporter intensities cannot become input even if a caller passes additional observations.
                target = by_clock.reindex(columns=[center + 10]).to_numpy(float)[:, 0]
            for j in np.flatnonzero(valid):
                cell = int(track_ids[j])
                prior = history[cell]
                base = float(np.median(previous[j]))
                y = (
                    np.log2(base / target[j])
                    if np.isfinite(target[j]) and target[j] > 0
                    else np.nan
                )
                known = [rec[2] for rec in prior]
                matched = [rec[2] for rec in prior if rec[1] == levels[i]]
                row = {
                    "id": f"{field}/{pulse}/{cell}",
                    "site": info["site"],
                    "acquisition": info["acquisition"],
                    "field": field,
                    "track": cell,
                    "minute": pulse,
                    "role": role,
                    "response": y,
                    "dose_rank": rank[levels[i]],
                    "relative_level": scaled[i],
                    "logged_level": levels[i],
                    "pulse_index": i,
                    "gap": pulse - pulses[i - 1] if i else pulse,
                    "previous_level": scaled[i - 1] if i else 0.0,
                    "baseline": base,
                    "log_start": np.log2(base),
                    "pretrend": np.log2(previous[j, 2] / previous[j, 0]),
                    "precurve": np.log2(
                        previous[j, 0] * previous[j, 2] / previous[j, 1] ** 2
                    ),
                    "pre_6": previous[j, 0],
                    "pre_4": previous[j, 1],
                    "pre_2": previous[j, 2],
                    "history_count": len(known),
                    "matched_count": len(matched),
                    "last_response": known[-1] if known else np.nan,
                    "personal_median": np.median(known) if known else np.nan,
                    "personal_mad": (
                        np.median(np.abs(np.asarray(known) - np.median(known)))
                        if known
                        else np.nan
                    ),
                    "matched_dose_median": np.median(matched) if matched else np.nan,
                    "relative_start": (
                        np.log2(base / np.median([rec[0] for rec in prior]))
                        if prior
                        else 0.0
                    ),
                }
                for (k, t), values in reserve.items():
                    row[f"activation_{k:g}_{t}"] = values[pulse]
                rows.append(row)
                if role == "calibration" and np.isfinite(y):
                    prior.append((base, levels[i], y))
    return pd.DataFrame.from_records(rows)


def assemble(root):
    fields = root / "fields"
    register = json.loads((fields / "early_registry.json").read_text())
    counts = {}
    for field, stamp in register.items():
        src = fields / field
        if digest(src / "source_registry.json") != stamp:
            raise ValueError("Physical registry changed")
        record = json.loads((src / "source_registry.json").read_text())
        if digest(src / "early.csv.gz") != record["early_sha256"]:
            raise ValueError("Masked observations changed")
        traces = pd.read_csv(src / "early.csv.gz", float_precision="round_trip")
        info = record["field"]
        counts[field] = {}
        variants = (
            [("primary", 0), ("one_frame", 2)]
            if info["site"] == "Curie"
            else [("primary", 0)]
        )
        for variant, shift in variants:
            table = event_table(traces, info, field, shift)
            dest = root / "events" / variant
            dest.mkdir(exist_ok=True, parents=True)
            if table.empty:
                counts[field][variant] = {"calibration": 0, "held": 0}
                continue
            if (
                table.id.duplicated().any()
                or table.loc[table.role == "held", "response"].notna().any()
            ):
                raise ValueError("Invalid early decision table")
            output = dest / (field + ".csv.gz")
            table.to_csv(
                output, index=False, compression={"method": "gzip", "mtime": 0}
            )
            counts[field][variant] = {
                **table.role.value_counts().to_dict(),
                "sha256": digest(output),
            }
        print(field, counts[field], flush=True)
    (root / "events/registry.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    assemble(args.root)

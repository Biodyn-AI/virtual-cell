"""Form a second independent-in-time forecast issue without decoding its later centroid."""

import argparse
from collections import defaultdict
import gzip
from pathlib import Path
import numpy as np
from repeat_migration_study import write

REFERENCE_AREA = 149.6069624972
LINEAR = [0, 1, 2, 3, 8, 9]
AREA = [4, 5]
HEADER = "Lab Person Experiment Technical_replicate Condition Folder Cell_id Timepoint".split()


def normalize(histories, reference=REFERENCE_AREA):
    x = np.array(histories, dtype=float, copy=True)
    medians = np.median(x[:, :, 5], axis=1)
    if not np.isfinite(medians).all() or np.any(medians <= 0):
        raise ValueError("A seven-frame nuclear area must be finite and positive")
    factor = np.sqrt(reference / medians)
    x[:, :, LINEAR] *= factor[:, None, None]
    x[:, :, AREA] *= factor[:, None, None] ** 2
    return x, factor


def later_windows(times, first_issue):
    # The first past measurement starts strictly after the old t+3 forecast target.
    for last in sorted(t for t in times if t >= first_issue + 10):
        if all(t in times for t in range(last - 6, last + 1)):
            yield last


def raw_rows(path):
    with gzip.open(path, "rb") as stream:
        header = stream.readline().decode().strip().split("\t")
        if header[:8] != HEADER or len(header) != 18:
            raise ValueError("Unexpected geometry table layout")
        for line in stream:
            lab, person, exp, rep, condition, _, cell, time, raw = line.rstrip(
                b"\r\n"
            ).split(b"\t", 8)
            key = (
                int(lab),
                int(person),
                int(exp),
                int(rep[1:]),
                int(condition == b"T"),
                int(cell),
            )
            yield key, int(time), raw


def checked_geometry(raw, n=10):
    fields = raw.split(b"\t")[:n]
    if len(fields) != n:
        raise ValueError("Missing geometry columns")
    return [float(v) if v not in (b"NA", b"", b"NaN") else np.nan for v in fields]


def extract_later(path, original):
    all_times = defaultdict(set)
    initial = {tuple(row[:6]): int(row[6]) for row in original}
    if len(initial) != len(original):
        raise ValueError("Repeated original track")
    for key, t, _ in raw_rows(path):
        if key in initial:
            if t in all_times[key]:
                raise ValueError("Duplicate track time")
            all_times[key].add(t)
    candidates = {
        key: iter(later_windows(all_times[key], t)) for key, t in initial.items()
    }
    active = {
        key: t for key, seq in candidates.items() if (t := next(seq, None)) is not None
    }
    issued = {}
    rejected_area = 0
    while active:
        # Only convert geometry in the currently requested seven past frames.
        windows = {key: np.full((7, 10), np.nan) for key in active}
        for key, t, raw in raw_rows(path):
            if key in active and 0 <= active[key] - t <= 6:
                windows[key][t - active[key] + 6] = checked_geometry(raw)
        retry = {}
        for key, t in active.items():
            history = windows[key]
            if np.isfinite(history).all():
                if np.median(history[:, 5]) > 0:
                    issued[key] = (t, history)
                else:
                    rejected_area += 1
            elif (next_time := next(candidates[key], None)) is not None:
                retry[key] = next_time
        active = retry
    keys = [key for key in initial if key in issued]
    ids = np.asarray([(*key, issued[key][0]) for key in keys], int).reshape(-1, 7)
    histories = np.asarray([issued[key][1] for key in keys], float).reshape(-1, 7, 10)
    return ids, histories, rejected_area


def prepare(source, work):
    with (
        np.load(source / "inputs.npz") as body,
        np.load(source / "nucleus/inputs.npz") as nucleus,
    ):
        ids = body["ids1"]
        x = body["x1"]
        unique, inv = np.unique(ids[:, :6], axis=0, return_inverse=True)
        a = np.median(x[:, :, 5], axis=1)
        reference = np.median([np.median(a[inv == j]) for j in range(len(unique))])
        if reference != REFERENCE_AREA or not np.array_equal(nucleus["ids1"], ids):
            raise ValueError("Development reference or keys changed")
        bank = {
            "ids1": ids,
            "x1": x,
            "body_y1": body["y1"],
            "nucleus_y1": nucleus["y1"],
        }
        stats = {
            "reference_area": reference,
            "training_windows": len(x),
            "training_tracks": len(unique),
            "numeric_later_targets_read": 0,
        }
        for lab in (2, 3):
            old, old_x = body[f"ids{lab}"], body[f"x{lab}"]
            later, hist, rejected = extract_later(
                source / f"geometry_lab{lab}.tsv.gz", old
            )
            eligible = np.median(old_x[:, :, 5], axis=1) > 0
            bank[f"ids{lab}"] = np.concatenate([old[eligible], later])
            bank[f"x{lab}"] = np.concatenate([old_x[eligible], hist])
            bank[f"phase{lab}"] = np.repeat([0, 1], [eligible.sum(), len(later)])
            stats[str(lab)] = {
                "original_tracks": len(old),
                "original_rejected": int((~eligible).sum()),
                "later_histories": len(later),
                "later_nonpositive": rejected,
            }
        np.savez_compressed(work / "early.npz", **bank)
        write(work / "histories.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.work)

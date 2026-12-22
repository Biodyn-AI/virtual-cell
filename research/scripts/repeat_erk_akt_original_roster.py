"""Verify clock and cross-compartment coverage in Amsterdam's pre-filtered example."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def availability(nuclei, cytoplasm):
    frames = (1, 11, 21)
    labels = {}
    for row in csv.DictReader(nuclei):
        frame = int(row["ImageNumber"])
        if frame not in frames:
            continue
        key = frame, int(row["ObjectNumber"])
        if key in labels:
            raise ValueError("Duplicate original nucleus identity")
        labels[key] = row["TrackObjects_Label_3"]
    linked = {frame: Counter() for frame in frames}
    pairs = set()
    for row in csv.DictReader(cytoplasm):
        frame, parent = int(row["ImageNumber"]), int(row["Parent_Nuclei"])
        if frame not in frames or parent == 0:
            continue
        key = frame, parent
        if key not in labels or key in pairs:
            raise ValueError("Duplicate or unknown nuclear parent for cytoplasm")
        pairs.add(key)
        if labels[key].lower() not in ("nan", "", "0"):
            linked[frame][labels[key]] += 1
    unique = {frame: {k for k, v in linked[frame].items() if v == 1} for frame in frames}
    # Could this track have been enrolled at issue time, regardless of its later fate?
    issue = unique[1] & unique[11]
    return {
        "first_and_issue_unique_tracks": len(issue),
        "of_those_linked_at_later_frame": len(issue & unique[21]),
        "by_frame": {
            str(frame): {
                "nuclei": sum(t == frame for t, _ in labels),
                "with_cytoplasmic_parent": sum(t == frame for t, _ in pairs),
                "unique_paired_tracks": len(unique[frame]),
                "ambiguous_track_labels": sum(v > 1 for v in linked[frame].values()),
            } for frame in frames
        },
    }


def verify(root):
    registration = root / "source_registration.json"
    record = json.loads(registration.read_text())
    for name in ("R_Output/CP_data_filter.R", "CP_Output/Image.csv", "CP_Output/Nuclei.csv", "CP_Output/Cytoplasm.csv"):
        if digest(root / name) != record["members"][name]["archive_sha256"]:
            raise ValueError("Unregistered source or pipeline")
    recipe = (root / "R_Output/CP_data_filter.R").read_text()
    if re.findall(r"^time_interval\s*<-\s*([\d.]+)\s*$", recipe, re.M) != ["4.5"]:
        raise ValueError("Original acquisition interval is ambiguous")
    with (root / "CP_Output/Image.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["ImageNumber"]) for row in rows] != list(range(1, 28)):
        raise ValueError("Unknown physical image sequence")
    with (root / "CP_Output/Nuclei.csv").open(newline="") as n, (root / "CP_Output/Cytoplasm.csv").open(newline="") as c:
        outcome = availability(n, c)
    return outcome | {
        "native_frames": len(rows),
        "minutes_per_frame": 4.5,
        "times_minutes": [0.0, 45.0, 90.0],
        "original_git_revision": record["revision"],
        "registration_sha256": digest(registration),
        "scope": "One raw exported movie. Only frame, parent, object and track identity columns were used.",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    save_json(args.root / "original_roster.json", verify(args.root))

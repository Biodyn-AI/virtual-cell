"""Build the Harvard time-limited issue from native cytosolic EKAREV and physical coordinates."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from repeat_erk_poststim import issue_features
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_npz, save_json


class UnavailableLandmark(ValueError):
    def __init__(self, indices, minutes):
        super().__init__("A requested landmark lacks a qualifying distinct native measurement")
        self.indices = indices
        self.minutes = minutes


def clock_indices(times, onset, minutes):
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid native acquisition clock")
    elapsed = times - times[onset]
    indices = [int(np.argmin(np.abs(elapsed-m))) for m in minutes]
    if np.any(np.abs(elapsed[indices] - minutes) > 4) or np.any(np.diff(indices) <= 0):
        raise UnavailableLandmark(indices, elapsed[indices].tolist())
    return indices


def physical_cells(xy, values):
    grouped = defaultdict(list)
    for row, (position, value) in enumerate(zip(xy, values, strict=True)):
        if np.isfinite(position).all() and np.all(np.asarray(position)>0) and np.isfinite(value) and value > 0:
            grouped[tuple(position)].append((row, value))
    cells, conflicting = {}, 0
    for coordinates, rows in sorted(grouped.items()):
        numbers = [v for _, v in rows]
        if max(numbers)-min(numbers) > 1e-8:
            conflicting += 1
        else:
            cells[coordinates] = float(np.mean(numbers)), tuple(i for i, _ in rows)
    return cells, conflicting


def linked_endpoint(rows, future):
    matches = [v for v, source_rows in future.values() if not set(source_rows).isdisjoint(rows)]
    if len(matches) == 1:
        return matches[0], "unique"
    return np.nan, "branched" if len(matches)>1 else "unobserved"


def read_source(folder, name, include_endpoint=False):
    path = folder / name
    members = json.loads((folder/"archive_members.json").read_text())
    sha = members["dualsensors/"+name]["sha"]
    if digest(path) != sha:
        raise ValueError("Original Harvard HDF5 differs from the published hash")
    with h5py.File(path) as h:
        f = h["field1"]
        times = f["timestamp1"][:]
        indices = clock_indices(times, 21, [15,30,45,90])
        frames = []
        # The issue branch checks the measurement clock at 90 min but never its cells or values.
        for idx in indices[:4 if include_endpoint else 3]:
            frames.append(physical_cells(f["cellpath"][idx, :, :].T, f["outputsignal1"][1, idx, :]))
    return frames, (times[indices] - times[21]).tolist(), indices, sha


def issue_fields(root):
    folder = root / "metadata/harvard_dualsensor"
    stage = root / "poststim"
    history = np.load(stage / "historical_native.npz", allow_pickle=False)
    members = json.loads((folder/"archive_members.json").read_text())
    rows, flags, groups, codes, source = [], [], [], [], {}
    for member in sorted(k for k in members if k.endswith(".h5")):
        field = Path(member).name
        try:
            frames, minutes, indices, sha = read_source(folder, field)
        except UnavailableLandmark as gap:
            source[field] = {"excluded": str(gap), "sha256": members[member]["sha"],
                             "native_minutes": gap.minutes, "zero_based_indices": gap.indices}
            continue
        values = [[v[0] for v in cells.values()] for cells, _ in frames]
        # Figure 6B names 100 ng/mL BTC, without an added insulin stimulus.
        keys, predictors = issue_features(*values, "BTC", 100, 0)
        if not np.array_equal(keys, np.arange(len(values[-1]))):
            raise ValueError("Physical enrollment and issue keys differ")
        source[field] = {"native_minutes": minutes, "zero_based_indices": indices, "sha256": sha,
                         "registered_positions_per_frame": [len(v) for v in values],
                         "conflicts_per_frame": [c for _,c in frames]}
        for coords, (_, trajectories) in frames[-1][0].items():
            codes.append(field+"/"+float(coords[0]).hex()+"/"+float(coords[1]).hex())
            groups.append(field)
            flags.append(",".join(str(i) for i in trajectories))
        rows.append(predictors)
    if len(source) != 3:
        raise ValueError("Expected three original Harvard conditions")
    if not rows:
        raise ValueError("Every registered field lacks a qualifying native clock")
    query = np.vstack(rows)
    file = stage/"harvard_masked.npz"
    save_npz(file, dict(x=history["x"], y=history["y"], groups=history["groups"], query_x=query, ids=np.asarray(codes)))
    keyfile = stage/"harvard_issue_tracking.npz"
    save_npz(keyfile, dict(ids=np.asarray(codes), fields=np.asarray(groups), trace_ids=np.asarray(flags)))
    save_json(stage/"harvard_masked.json", {"packet": digest(file), "tracks": digest(keyfile),
              "protocol": digest(stage/"repeat_erk_poststim_cross_assay_plan.md"), "fields": source})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    issue_fields(parser.parse_args().root)

"""Build confirmed native-frame ERK inputs aligned to the original stimulus clock."""
import argparse
import json
from pathlib import Path

import numpy as np

from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def native_minutes(stimulus_index, frequency, minutes):
    offsets = np.asarray(minutes, dtype=float) / frequency
    if frequency <= 0 or np.any(np.abs(offsets - np.round(offsets)) > 1e-8):
        raise ValueError("A requested landmark is not a native frame")
    return [int(stimulus_index + round(value)) for value in offsets]


def positive_log2(values):
    values = np.asarray(values, dtype=float)
    mask = np.isfinite(values) & (values > 0)
    return np.flatnonzero(mask), np.log2(values[mask])


def issue_features(early, middle, current, ligand, ligand_ng_ml, insulin_ug_ml):
    # The independent field medians use all measured cells at each earlier observation.
    medians = []
    for frame in (early, middle, current):
        rows, log_values = positive_log2(frame)
        if not len(rows):
            raise ValueError("Missing complete field at a pre-issue landmark")
        medians.append(np.median(log_values))
    field_iqr = np.subtract(*np.quantile(log_values, [0.75, 0.25]))
    extra = [*medians, field_iqr, float(ligand == "EGF"), float(ligand == "BTC")]
    for amount in (ligand_ng_ml, insulin_ug_ml):
        known = amount is not None
        if known and (not np.isfinite(amount) or amount < 0):
            raise ValueError("Invalid recorded dose")
        extra.extend((np.log1p(amount) if known else 0.0, float(known)))
    return rows, np.column_stack((log_values, np.tile(extra, (len(rows), 1))))


def historical(root):
    members = json.loads((root / "metadata/clemson_historical_receipt.json").read_text())["sources"]
    hashes = {v["name"]: v["sha256"] for v in members}
    native = native_minutes(4, 15, [15, 30, 45, 90])
    x_groups, y_groups, labels, enrollment = [], [], [], {}
    for kind, egf, insulin in (("high_dose", 20, 10), ("low_dose", 2, 1)):
        for recording in ("fig2", "figs3"):
            arrays = []
            for division in ("divided", "undivided"):
                name = f"data/raw/mcf10a/{kind}/{recording}/{division}/ERKRatio.csv"
                path = root / "sources/Clemson" / name
                if digest(path) != hashes[name]:
                    raise ValueError("Original ERK trajectories changed")
                arrays.append(np.genfromtxt(path, delimiter=",", usecols=native))
            traces = np.vstack(arrays)
            rows, x = issue_features(*traces[:, :3].T, "EGF", egf, insulin)
            observed, y = positive_log2(traces[rows, 3])
            key = f"{kind}/{recording}"
            x_groups.append(x[observed])
            y_groups.append(y)
            labels.extend([key] * len(y))
            enrollment[key] = {"eligible": len(rows), "observed": len(y)}
    return dict(x=np.vstack(x_groups), y=np.concatenate(y_groups), groups=np.array(labels)), enrollment


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    folder = args.root / "poststim"
    folder.mkdir(exist_ok=True)
    package, enrollment = historical(args.root)
    out = folder / "historical_native.npz"
    save_npz(out, package)
    save_json(folder / "historical_native.json", {"historical_sha256": digest(out), "cohorts": enrollment,
              "native_zero_based_columns": [5, 6, 7, 10], "post_stimulus_minutes": [15, 30, 45, 90]})

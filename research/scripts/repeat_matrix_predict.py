"""Estimate a missing central growth measurement from a new three-by-three dose grid."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_matrix import features, geometry, transpose
from repeat_tabicl_regression import tabicl_predict


def query_features(rows, columns, surrounding):
    rows = np.asarray(rows, float)
    columns = np.asarray(columns, float)
    values = np.asarray(surrounding, float)
    if rows.shape != (3,) or columns.shape != (3,) or values.shape != (8,):
        raise ValueError(
            "Supply three concentrations per axis and eight surrounding measurements"
        )
    if (
        not np.isfinite(np.r_[rows, columns, values]).all()
        or min(rows.min(), columns.min()) <= 0
    ):
        raise ValueError(
            "All inputs must be finite and concentrations must be positive"
        )
    if not np.all(np.diff(rows) > 0) or not np.all(np.diff(columns) > 0):
        raise ValueError("List each concentration axis in increasing order")
    logs = np.log([rows, columns])
    ratios = (logs[:, 1] - logs[:, 0]) / (logs[:, 2] - logs[:, 0])
    return np.r_[values, ratios][None, :]


def predict(history, query, weights):
    x, y = history["x"], history["y"]
    fit = history["anchor"] & np.isfinite(x).all(1) & np.isfinite(y)
    if np.isfinite(y[~history["anchor"]]).any() or not fit.any():
        raise ValueError("Use a masked receiving-site calibration archive")
    training = np.concatenate([x[fit], transpose(x[fit])])
    targets = np.tile(y[fit], 2) - geometry(training)["coons"]
    paired = np.concatenate([query, transpose(query)])
    estimates = tabicl_predict(
        features(training),
        targets,
        features(paired),
        weights,
        "cpu",
        8,
        query_batch_size=192,
    )
    return float((estimates["median"] + geometry(paired)["coons"]).mean())


def predict_from_full_archive(root, site, query, weights):
    from repeat_matrix_analog import released_history, direct_cat, conditioned

    x, y, _, _ = released_history(root, site)
    local = conditioned(x, y, query, weights, regional_only=True)["region/median"]
    tree = direct_cat(x, y, query)
    return float((0.75 * local + 0.25 * tree).item())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--history", type=Path)
    mode.add_argument(
        "--archive-root",
        type=Path,
        help="Directory containing the released site training arrays",
    )
    p.add_argument("--site", choices=("FF", "FG"))
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--rows", required=True, nargs=3, type=float)
    p.add_argument("--columns", required=True, nargs=3, type=float)
    p.add_argument(
        "--surrounding",
        required=True,
        nargs=8,
        type=float,
        help="Row-major measurements with the center omitted, in the calibration assay's units",
    )
    a = p.parse_args()
    query = query_features(a.rows, a.columns, a.surrounding)
    if a.archive_root:
        if a.site is None:
            p.error("--archive-root requires --site")
        value = predict_from_full_archive(a.archive_root, a.site, query, a.weights)
    else:
        with np.load(a.history) as history:
            value = predict(history, query, a.weights)
    print(
        json.dumps(
            {
                "central_measurement": value,
                "units": "same as the receiving-site calibration assay",
            }
        )
    )

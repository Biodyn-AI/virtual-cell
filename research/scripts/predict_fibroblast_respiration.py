"""Forecast post-oligomycin oxygen consumption from three basal measurements per well."""

import argparse
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

from repeat_fibroblast_respiration_fit import (
    balanced_subset,
    history_features,
    median_groups,
)
from repeat_fibroblast_respiration_model import native_forecast, prepare
from repeat_turnover_sparse_predict import public

# Identical to the common numerical selector receipt obtained before either site's outcomes.
COMMON_WEIGHTS = np.array([0.40, 0.05, 0.55])


def predict(early, calibration, tabicl, kumo, *, native_only=False):
    """Issue every requested well, using complete previous physical dates for calibration."""
    if not native_only and (tabicl is None or kumo is None):
        raise ValueError("Supply both original public checkpoints for the common model")
    with tempfile.TemporaryDirectory(prefix="respiratory-forecast-") as path:
        root = Path(path)
        folder = root / "assay"
        folder.mkdir()
        (folder / "early.csv").symlink_to(Path(early).resolve(strict=True))
        (folder / "calibration.csv").symlink_to(Path(calibration).resolve(strict=True))
        f, ex, groups, y, training, querying = prepare(root, "assay")
        tr = np.flatnonzero(training)
        q = np.flatnonzero(querying)
        if len(tr) == 0 or len(q) == 0 or f.date.iloc[tr].max() >= f.date.iloc[q].min():
            raise ValueError("Calibration must precede all forecast acquisitions")
        native, slope, _ = native_forecast(f, ex, groups, y, tr, q)
        out = pd.DataFrame(
            {
                "well_id": f.well_id.iloc[q].to_numpy(),
                "native_pmol_min_well": native["kinetic/donor_condition"],
            }
        )
        if native_only:
            return out
        if f.date.iloc[tr].nunique() < 2:
            raise ValueError(
                "Public component training requires at least two calibration dates"
            )
        with np.load(root / "models/assay_features.npz") as features:
            full = features["full"]
    # Reuse the reference implementation's training-only encodings, balanced well selection
    # and physical-culture grouping. Only the two public estimates in the frozen model run.
    h, k = history_features(f, groups, ex.center.to_numpy(), y, tr, q)
    x = np.c_[full[tr], h]
    future = np.c_[full[q], k]
    gx, group_ids, _ = median_groups(x, groups[tr])
    gq, _, expand = median_groups(future, groups[q])
    gy, y_ids, _ = median_groups(y[tr, None], groups[tr])
    if not np.array_equal(group_ids, y_ids):
        raise ValueError("Inconsistent historical culture identity")
    sample = public(gx, gy[:, 0], gq, "tabicl", tabicl)["median"]
    by_well = sample[expand] + slope * ex.deviation.to_numpy()[q]
    idx = balanced_subset(f, tr, 1536)
    direct = public(x[idx], y[tr[idx]], future, "kumo_large", kumo)["median"]
    out["tabicl_pmol_min_well"] = by_well
    # Widen the original float32 estimates so the CSV preserves their exact binary values.
    out["kumo_pmol_min_well"] = np.asarray(direct, dtype=np.float64)
    out["forecast_pmol_min_well"] = (
        np.column_stack([out.native_pmol_min_well, by_well, direct]) @ COMMON_WEIGHTS
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--early",
        type=Path,
        required=True,
        help="Basal-only calibration and target well table",
    )
    p.add_argument(
        "--calibration",
        type=Path,
        required=True,
        help="Earlier measured well IDs and post-oligomycin responses",
    )
    p.add_argument("--tabicl", type=Path, help="Pinned TabICLv2 regression checkpoint")
    p.add_argument(
        "--kumo-cache",
        type=Path,
        help="Offline model hub containing the original Kumo Large revision",
    )
    p.add_argument(
        "--native-only",
        action="store_true",
        help="Return the standalone mechanistic component",
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    predict(
        a.early, a.calibration, a.tabicl, a.kumo_cache, native_only=a.native_only
    ).to_csv(a.output, index=False)

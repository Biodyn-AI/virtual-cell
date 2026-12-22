"""Describe feature breadth and outlier sensitivity of a released physical repeat comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_imaging_audit import digest
from repeat_painting_crossstudy_replicates_score import physical_reference
from scipy.stats import trim_mean


def paired_summary(measured, one_plate, forecast, features):
    gains = np.abs(one_plate - measured) - np.abs(forecast - measured)
    per_chemical = gains.mean(axis=1)
    return {
        "mean_paired_gain": float(per_chemical.mean()),
        "median_paired_gain": float(np.median(per_chemical)),
        "trimmed_mean_paired_gain_10pct": float(trim_mean(per_chemical, 0.1)),
        "chemicals_lower_error": int((per_chemical > 0).sum()),
        "chemicals_tied": int((per_chemical == 0).sum()),
        "eligible_chemicals": len(per_chemical),
        "feature_gains": dict(zip(features, gains.mean(axis=0).tolist())),
    }


def audit(root):
    seal = json.loads((root / "crossstudy_u2os/release.json").read_text())["sha256"]
    report = {}
    for cohort in ("crossstudy_u2os", "crossstudy_u2os_freshdonor"):
        folder = root / cohort
        reference = json.loads((folder / "replicate_aware/scores.json").read_text())
        with np.load(folder / "truth.npz") as truth:
            index = pd.Index(truth["ids"])
            features = truth["features"][:8].tolist()
            for site in ("31", "32"):
                rows = {}
                for name, p in [
                    (
                        "foundation/direct_median",
                        root / "foundation" / cohort / ("site" + site + ".npz"),
                    ),
                    (
                        "replicate/replicate_ensemble",
                        folder / "replicate_aware/forecasts.npz",
                    ),
                ]:
                    if digest(p) != seal[str(p.relative_to(root))]:
                        raise ValueError("Frozen forecast changed")
                    with np.load(p) as bank:
                        locations = index.get_indexer(bank["ids" + site])
                        assert (locations >= 0).all()
                        raw = truth["profile" + site][:, locations, :8]
                        present = np.isfinite(raw).all(2)
                        raw = np.where(present[:, :, None], raw, np.nan)
                        keep, one, rest = physical_reference(
                            raw, truth["plates" + site], site
                        )
                        column = (
                            bank["labels" + site].tolist().index(name.split("/")[1])
                        )
                        pred = bank["values" + site][keep, column]
                        row = paired_summary(
                            np.nanmean(rest, axis=0), one, pred, features
                        )
                    known = reference[site]["matched_physical_reference"]
                    np.testing.assert_allclose(
                        row["mean_paired_gain"],
                        known["gains_over_remeasurement"][name]["gain"],
                        atol=2e-6,
                    )
                    assert row["eligible_chemicals"] == known["held_with_reference"]
                    rows[name] = row
                report[cohort + "/" + site] = rows
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("painting", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    options.output.write_text(
        json.dumps(audit(options.painting), indent=2, allow_nan=False) + "\n"
    )

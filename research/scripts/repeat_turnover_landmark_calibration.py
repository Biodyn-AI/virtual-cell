"""Describe the physical repeatability of F55 calibration effects without query outcomes."""

import sys
from pathlib import Path

import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_landmark_review import align
from repeat_turnover_perturbation_identifiability import disjoint_covariances
from repeat_turnover_sparse_source import save_json
from scipy.stats import spearmanr


def review(root):
    report = {}
    for site in ("zurich", "dundee"):
        with (
            np.load(root / (site + "_local.npz")) as late,
            np.load(root / (site + "_early.npz")) as early,
            np.load(root / "models" / (site + "_boosted.npz")) as bank,
        ):
            if np.isfinite(late["physical"][~late["anchor"]]).any() or np.any(
                late["count"][~late["anchor"]]
            ):
                raise ValueError("Held measurement in local file")
            genes = bank["anchors"]
            local_index = align(late["ids"], genes)
            early_index = align(early["ids"], genes)
            if not (
                late["anchor"][local_index].all() and early["anchor"][early_index].all()
            ):
                raise ValueError("Outside observed local calibration roles")
            y = late["physical"][local_index]
            q = early["physical"][early_index]
            dy = np.diff(np.nanmedian(y, axis=2), axis=1).ravel()
            qq = np.diff(np.nanmedian(q, axis=3), axis=2)[:, :, 0]
            if not np.isfinite(dy).all() or not np.isfinite(qq).all():
                raise ValueError("Missing both-arm calibration measurement")
            reps = [disjoint_covariances(q[:, t, 0], q[:, t, 1]) for t in (0, 1)] + [
                disjoint_covariances(y[:, 0], y[:, 1])
            ]
            me = {
                k: float(v)
                for k, v in zip(
                    bank["component_names"],
                    abs(bank["oof"] - dy[:, None]).mean(0),
                    strict=True,
                )
            }
            cross = [float(spearmanr(qq[:, t], dy).statistic) for t in (0, 1)]
            report[site] = {
                "observed_local_calibration_genes": len(genes),
                "earliest_second_24h_disjoint_physical_contrasts": reps,
                "median_disjoint_physical_spearman": [
                    float(np.median([v["spearman"] for v in group])) for group in reps
                ],
                "early_late_aggregate_spearman": cross,
                "physical_signed_effect_median": float(np.median(dy)),
                "local_cross_fitted_MAE": me,
                "boosted_forecast_source_sha256": digest(
                    root / "models" / (site + "_boosted.npz")
                ),
            }
            print(
                site,
                report[site]["median_disjoint_physical_spearman"],
                cross,
                me["null/median"],
                me["direct/forest_96"],
                flush=True,
            )
    save_json(root / "checks" / "calibration_physical_resolution.json", report)


if __name__ == "__main__":
    review(Path(sys.argv[1]))

"""Measure full-screen repeat agreement across the same two independent laboratories."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from organoid_recipient_calibration_score import weighted_correlation
from organoid_weke_score import paired
from pancrispr_landmark_score import output_fit, calibrations, ranking
from pancrispr_physical_replication import (
    selected_rows,
    development_targets,
    PHYSICAL,
    LABS,
)


def measure(root):
    study = root / "analyses" / PHYSICAL
    old = root / "analyses/2026-11-30-fitness-transfer"
    report = {}
    with np.load(old / "inputs.npz") as axes:
        dev = axes["development"]
        cell = axes["cells"]
    for source, target in [LABS, LABS[::-1]]:
        with np.load(study / (source + "_frozen.npz")) as bank:
            symbols = bank["symbols"]
            cells = bank["cells"]
            tissues = bank["tissues"]
            np.testing.assert_array_equal(cells, cell[~dev])
            historic_source = development_targets(
                old / (source + ".csv"), cell[dev], symbols
            )
            historic_target = development_targets(
                old / (target + ".csv"), cell[dev], symbols
            )
            other_lab = selected_rows(old / (source + ".csv"), cells, symbols)
            target_values = selected_rows(old / (target + ".csv"), cells, symbols)
            predictions = calibrations(
                other_lab, output_fit(historic_source, historic_target)
            )
            predictions["landmark_project"] = bank["predictions"][
                bank["methods"].tolist().index("project")
            ]
            predictions["historical_median"] = np.broadcast_to(
                np.nanmedian(historic_target, axis=0), target_values.shape
            )
            mask = np.isfinite(other_lab) & np.isfinite(target_values)
            y = np.where(mask, target_values, np.nan)
            losses = {}
            methods = {}
            w = np.ones((1, len(y)))
            for name, p in predictions.items():
                losses[name] = np.nanmean(np.abs(y - p), axis=1)
                rho, top, _ = ranking(y, p)
                methods[name] = dict(
                    mae=float(losses[name].mean()),
                    by_donor=losses[name].tolist(),
                    within_tissue=float(weighted_correlation(y, p, tissues, w)[0]),
                    spearman=rho,
                    top100=top,
                )
            draws = np.random.default_rng(81572).integers(0, len(y), (10000, len(y)))
            report[source + "_to_" + target] = dict(
                donors=len(y),
                genes=len(symbols),
                measured=int(mask.sum()),
                methods=methods,
                gain_full_calibrated_over_landmarks=paired(
                    losses["affine40"], losses["landmark_project"], draws
                ),
                fraction_of_mae_gain=(
                    methods["historical_median"]["mae"]
                    - methods["landmark_project"]["mae"]
                )
                / (methods["historical_median"]["mae"] - methods["affine40"]["mae"]),
            )
    (study / "full_repeat_reference.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    with threadpool_limits(3):
        measure(p.parse_args().root)

"""Estimate viability at an unmeasured concentration using four measured neighbors."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_drug_dose import forecast
from repeat_drug_dose_robust import predict


def make_query(history, site, compound, concentrations, neighbors):
    doses = np.asarray(concentrations, float)
    measured = np.asarray(neighbors, float)
    if (
        doses.shape != (5,)
        or not np.isfinite(doses).all()
        or doses.min() <= 0
        or (np.diff(doses) <= 0).any()
    ):
        raise ValueError(
            "Supply five positive finite strictly increasing concentrations in micromolar"
        )
    if measured.shape != (4,) or not np.isfinite(measured).all():
        raise ValueError(
            "Supply four finite fractions for concentration positions 1, 2, 4 and 5"
        )
    train = history["training"]
    if not ((history["site"] == site) & (history["drug"] == compound) & train).any():
        raise ValueError(
            "The reference archive has no calibration cells for this study and chemical"
        )
    query = {
        "site": site,
        "drug": compound,
        "family": "new_query",
        "training": False,
        "target_train": np.nan,
        "neighbors": measured,
        "concentrations_log10": np.log10(doses),
    }
    # Concatenation promotes string widths, so a query site or family never gets truncated.
    return {
        k: np.concatenate([history[k][train], np.asarray([v])])
        for k, v in query.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--history",
        required=True,
        type=Path,
        help="Sealed dose or dose_replication inputs.npz",
    )
    p.add_argument("--site", required=True)
    p.add_argument("--compound", required=True, help="Full InChIKey")
    p.add_argument("--micromolar", type=float, nargs=5, required=True)
    p.add_argument("--neighbors", type=float, nargs=4, required=True)
    tabular = [
        f"tabicl_{prior}_{summary}"
        for prior in ("direct", "linear", "hill")
        for summary in ("mean", "median")
    ]
    p.add_argument("--model", choices=["original", "robust", *tabular], required=True)
    p.add_argument(
        "--weights", type=Path, help="Local published TabICLv2 regression checkpoint"
    )
    p.add_argument("--device", default="cpu", help="TabICLv2 inference device")
    a = p.parse_args()
    if a.model in tabular and a.weights is None:
        p.error("--weights is required for a TabICLv2 prediction")
    with np.load(a.history) as history:
        query = make_query(history, a.site, a.compound, a.micromolar, a.neighbors)
    if a.model in tabular:
        from repeat_drug_tabicl_data import encode
        from repeat_drug_tabicl_predict import infer

        which = a.model
        prior = which.split("_")[1]
        forecast_bank = infer(encode(query), a.weights, a.device, priors=[prior])
    else:
        which = "shaped_stack" if a.model == "original" else "robust_stack"
        forecast_bank = (forecast if a.model == "original" else predict)(query)
    pred = forecast_bank["values"][forecast_bank["names"].tolist().index(which), 0]
    print(
        json.dumps(
            {
                "site": a.site,
                "compound": a.compound,
                "micromolar": a.micromolar[2],
                "predicted_viability_fraction": float(pred),
                "model": which,
            }
        )
    )

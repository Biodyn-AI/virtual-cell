"""Check a predeclared drug-grid directional hypothesis with the two frozen public estimators."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_drug_data import digest, write_json
from repeat_drug_sequential import crossed_gain


def analyze(folder, followup):
    prefix = "followup_" if followup else ""
    plan = folder / "frozen_dose_spacing.md"
    f = folder / (prefix + "forecasts.npz")
    seal = json.loads((folder / (prefix + "forecast_seal.json")).read_text())
    if not plan.is_file() or seal["forecasts"] != digest(f):
        raise ValueError("Frozen directional comparison or numeric predictions changed")
    out = {}
    with (
        np.load(f) as z,
        np.load(folder / "truth.npz") as truth,
        np.load(folder / "native.npz") as native,
    ):
        q = ~native["training"]
        c = native["concentrations_log10"][q]
        family = z["family"]
        drug = z["drug"]
        y = truth["actual"]
        v = z["values"][
            [
                z["names"].tolist().index(k)
                for k in ("tabicl_hill_median", "tabicl_direct_median")
            ]
        ]
        if not np.array_equal(
            native["registry_index"][q], truth["registry_index"]
        ) or not np.array_equal(z["registry_index"], truth["registry_index"]):
            raise ValueError("Study rows disagree")
        for site in np.unique(z["site"]):
            m = (z["site"] == site) & np.isfinite(y)
            fold = 10 ** ((c[m, 3] - c[m, 1]) / 2)
            low = crossed_gain(v[:, m], y[m], family[m], drug[m], 0, 0.025)
            high = crossed_gain(v[:, m], y[m], family[m], drug[m], 0, 0.975)
            predicted = 1 if (site in ("Helsinki", "Oslo")) else -1
            out[site] = {
                "curves": int(m.sum()),
                "adjacent_fold_min_median_max": np.quantile(fold, [0, 0.5, 1]).tolist(),
                "mae_reduction_from_hill": low["gain"],
                "CI95": [low["lower_one_sided"], high["lower_one_sided"]],
                "matches_direction": bool(predicted * low["gain"] > 0),
                "role": "prospectively directional"
                if followup
                else "hypothesis source",
            }
    write_json(
        folder / (prefix + "dose_spacing.json"),
        {
            "definition": "Direct median MAE minus Hill-residual median MAE",
            "protocol_sha256": digest(plan),
            "sites": out,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--followup", action="store_true")
    o = p.parse_args()
    analyze(o.folder, o.followup)

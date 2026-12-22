"""Describe external assay prediction by historical chemistry and visible response shape."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_drug_data import digest, write_json
from repeat_drug_tabicl_score import assess


def shape_partition(observed):
    drop = observed[:, 1] - observed[:, 2]
    steep = drop >= 0.25
    reversal = drop <= -0.10
    return {
        "steep_decrease": steep,
        "reversal": reversal,
        "smaller_change": ~(steep | reversal),
    }


def score(folder, followup):
    prefix = "followup_" if followup else ""
    numeric = folder / (prefix + "forecasts.npz")
    plan = folder / "frozen_response_subgroups.md"
    receipt = json.loads((folder / (prefix + "forecast_seal.json")).read_text())
    nom = json.loads((folder / "selected_procedure.json").read_text())["selected"]
    if not plan.is_file() or digest(numeric) != receipt["forecasts"]:
        raise ValueError("Missing registered interpretation or forecast seal")
    if followup:
        legacy = json.loads((folder / "chemistry_verified.json").read_text())[
            "also_in_prior_primary_cohort"
        ]
    else:
        legacy = json.loads((folder / "chemistry.json").read_text())[
            "also_in_prior_cell_line_studies"
        ]
    studies = {}
    with (
        np.load(numeric) as bank,
        np.load(folder / "native.npz") as native,
        np.load(folder / "truth.npz") as truth,
    ):
        eligible = ~native["training"]
        q = native["registry_index"][eligible]
        if not np.array_equal(q, bank["registry_index"]) or not np.array_equal(
            q, truth["registry_index"]
        ):
            raise ValueError("Interpretation roster mismatch")
        y = truth["actual"]
        v = bank["values"]
        names = bank["names"].tolist()
        f = bank["family"]
        d = bank["drug"]
        seen = np.isin(d, legacy)
        masks = {
            "historically_present": seen,
            "historically_absent": ~seen,
            **shape_partition(native["neighbors"][eligible]),
        }
        for lab in np.unique(bank["site"]):
            reports = {}
            for k, sub in masks.items():
                select = (bank["site"] == lab) & np.isfinite(y) & sub
                fsub = f[select]
                dsub = d[select]
                counts = {
                    "curves": int(select.sum()),
                    "patients": len(set(fsub)),
                    "drugs": len(set(dsub)),
                }
                if counts["patients"] >= 2 and counts["drugs"] >= 2:
                    rep = assess(
                        names,
                        v[:, select],
                        y[select],
                        fsub,
                        dsub,
                        candidate=nom,
                        original_names=names[:48],
                    )
                    counts.update(
                        {
                            "fixed_mae": rep["mae"][nom],
                            "rank": 1
                            + sum(e < rep["mae"][nom] for e in rep["mae"].values()),
                            "nearest_rival": rep["expanded"]["best"],
                            "gain": rep["expanded"]["gain"],
                            "crossed_CI95": rep["expanded"]["family_drug_ci"],
                        }
                    )
                reports[k] = counts
            studies[lab] = reports
    write_json(
        folder / (prefix + "response_subgroups.json"),
        {"selected": nom, "interpretation_sha256": digest(plan), "sites": studies},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--followup", action="store_true")
    o = p.parse_args()
    score(o.folder, o.followup)

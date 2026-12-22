"""Recompute the primary reconstruction from original replicate columns and saved forecasts."""

import argparse
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd


def verify(source, folder):
    primary = "pathway_transfer"
    forecasts = json.loads((folder / "forecasts.json").read_text())
    scores = json.loads((folder / "scores.json").read_text())
    table = pd.read_excel(
        source / "lackner_Supplementary_Tables.xlsx", sheet_name="Table S2", header=3
    )
    table = table[
        (table["Pertubation"] == "Tr")
        & (table["Time"] == "24h")
        & (table["intra_day"] == "day1")
    ]
    table["Metabolite"] = table["Metabolite"].str.lower()
    with zipfile.ZipFile(source / "dimet_datasets_manuscript_DIMet.zip") as archive:
        name = next(
            k for k in archive.namelist() if k.endswith("/IsotopologuesProp.csv")
        )
        second = pd.read_csv(io.BytesIO(archive.read(name)), sep="\t").set_index("ID")
    report = {}
    for lab, rec in forecasts.items():
        errors = []
        for n in scores[lab]["held"]:
            pred = np.array(rec["predictions"][n][primary])
            if lab == "Stuttgart":
                sub = table.loc[
                    table.Metabolite == n, [f"m+{i}" for i in range(len(pred))]
                ]
                # The underlying exported fractions are percentages in three acquisitions.
                if len(sub) != 3:
                    raise ValueError(n)
                y = sub.apply(pd.to_numeric, errors="coerce").mean().values / 100.0
            else:
                y = (
                    second.loc[
                        [f"{n}_m+{i}" for i in range(len(pred))],
                        ["T48_AB_1", "T48_AB_2", "T48_AB_3"],
                    ]
                    .mean(axis=1)
                    .values
                )
            if not np.isfinite(y).all():
                raise ValueError(n)
            y = np.r_[y[0], y[1:] * (1 - y[0]) / sum(y[1:])] if sum(y[1:]) > 0 else y
            errors.append(abs(y - pred).sum() / 2)
        saved = scores[lab]["mean_tv"][primary]
        delta = abs(np.mean(errors) - saved)
        # Reproducibility table reports rounded or formula-evaluated technical means.
        if delta > 0.004:
            raise ValueError(f"{lab} source replay error {delta}")
        report[lab] = dict(
            pools=len(errors),
            replayed_mean=float(np.mean(errors)),
            saved=saved,
            absolute_difference=delta,
        )
    (folder / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    verify(a.source, a.folder)

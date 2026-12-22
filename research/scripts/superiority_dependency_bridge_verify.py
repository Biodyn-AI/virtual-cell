"""Audit genetic family separation and scores directly against the original assay releases."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from openpyxl import load_workbook


def original_values(root, assay, ids, drugs):
    values = np.full((len(ids), len(drugs)), np.nan)
    rows = {name: i for i, name in enumerate(ids)}
    annotations = defaultdict(set)
    if assay == "prism":
        archive = (
            root
            / "analyses/2026-12-06-superiority-drug/source/primary-screen-replicate-collapsed-logfold-change.csv"
        )
        with archive.open() as handle:
            reader = csv.reader(handle)
            head = next(reader)
            loc = {k: i for i, k in enumerate(head)}
            indices = [loc[k] for k in drugs]
            for row in reader:
                if row[0] in rows:
                    values[rows[row[0]]] = [
                        float(row[j]) if row[j] not in ("", "NA", "NaN") else np.nan
                        for j in indices
                    ]
        return values, annotations
    columns = {name: i for i, name in enumerate(drugs)}
    sums = np.zeros_like(values)
    counts = np.zeros(values.shape, int)
    wb = load_workbook(
        root / "analyses/2026-12-05-multitask-drug/source/gdsc2.xlsx",
        read_only=True,
        data_only=True,
    )
    sheet = wb.active
    sheet.reset_dimensions()
    it = sheet.values
    head = list(next(it))
    row_col, drug_col, auc_col, target_col = map(
        head.index, ["SANGER_MODEL_ID", "DRUG_ID", "AUC", "PUTATIVE_TARGET"]
    )
    for row in it:
        id_ = row[row_col]
        drug = str(row[drug_col])
        if id_ in rows and drug in columns and row[auc_col] is not None:
            i, j = rows[id_], columns[drug]
            sums[i, j] += float(row[auc_col])
            counts[i, j] += 1
            annotations[drug].add(str(row[target_col]))
    wb.close()
    return np.divide(sums, counts, out=values, where=counts > 0), annotations


def verify(root, folder):
    summary = json.loads((folder / "scores.json").read_text())
    out = {}
    for assay in ("prism", "gdsc2"):
        with (
            np.load(folder / f"{assay}_inputs.npz") as inputs,
            np.load(folder / f"{assay}_forecasts.npz") as model,
        ):
            pools = [
                set(inputs["aux_patients"]),
                set(inputs["patients"][inputs["training"]]),
                set(model["patients"]),
            ]
            if any(a & b for i, a in enumerate(pools) for b in pools[i + 1 :]):
                raise ValueError("A patient appears in multiple fitting/scoring roles")
            if len(pools[-1]) != len(model["patients"]):
                raise ValueError("Duplicate receiving family")
            actual, annotations = original_values(
                root, assay, model["ids"], model["drugs"]
            )
            with np.load(folder / f"{assay}_held.npz") as held:
                np.testing.assert_allclose(
                    actual, held["observed"], rtol=0, atol=1e-8, equal_nan=True
                )
            errors = np.nanmean(np.abs(model["values"] - actual), axis=2)
            names = model["names"].tolist()
            active = names.index("coupled")
            point = np.mean(errors, axis=1)
            saved = summary[assay + "/pooled"]["mae"]
            np.testing.assert_allclose(
                point, [saved[k] for k in names], rtol=0, atol=1e-9
            )
            draws = np.random.default_rng(1285).integers(
                actual.shape[0], size=(3000, actual.shape[0])
            )
            # Measure the biological pairing directly, preserving all other resources.
            paired = {}
            for rival in ("shuffled_coupling", "generic_cv", "equal_blend", "median"):
                delta = errors[names.index(rival)] - errors[active]
                paired[rival] = {
                    "gain": float(delta.mean()),
                    "ci95": np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist(),
                }
            mismatches = {
                d: sorted(annotations[d])
                for d, g in zip(model["drugs"], model["targets"])
                if annotations and annotations[d] != {g}
            }
            out[assay] = {
                "family_roles": [len(z) for z in pools],
                "observations": int(np.isfinite(actual).sum()),
                "matched_raw_outcomes": True,
                "paired_gain": paired,
                "source_vs_harmonized_target_differences": mismatches,
            }
    (folder / "verification.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        {
            k: (r["observations"], len(r["source_vs_harmonized_target_differences"]))
            for k, r in out.items()
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    verify(a.root, a.folder)

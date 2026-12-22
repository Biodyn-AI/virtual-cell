"""Verify new laboratories against original replicate columns and evaluate the selected winner's margin."""

import argparse
import json
from pathlib import Path
import warnings
import openpyxl
import numpy as np
import pandas as pd
from repeat_protein_score import confidence
from repeat_protein_fresh_data import LABS
from repeat_protein_transfer import pooled_stack


def original(folder, lab, labels, axis):
    path = folder / "source" / (lab.lower() + "_mmc2.xlsx")
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = book["D" if lab == "Guo" else "TableS1"]
    rows = iter(sheet.values)
    header = next(rows)
    if lab == "Lawrence":
        for _ in range(3):
            header = next(rows)
    columns = []
    for label in labels:
        if lab == "Lawrence":
            want = [label + " 1st replicate", label + " 2nd replicate"]
            columns.append([header.index(s) for s in want])
        else:
            columns.append(
                [
                    next(
                        i
                        for i, s in enumerate(header)
                        if isinstance(s, str)
                        and s.split("_", 1)[-1] == label + "_" + rep
                    )
                    for rep in ("a", "b")
                ]
            )
    ids = {a: i for i, a in enumerate(axis)}
    seen = set()
    out = np.full((len(labels), 2, len(axis)), np.nan)
    for r in rows:
        k = r[0]
        if lab == "Lawrence":
            if not isinstance(k, str) or not k.startswith(">sp|"):
                continue
            k = k.split("|")[1]
        if k not in ids:
            continue
        if k in seen:
            raise ValueError("Repeated evaluated raw accession")
        seen.add(k)
        for i, pair in enumerate(columns):
            for j, col in enumerate(pair):
                try:
                    v = float(r[col])
                except (TypeError, ValueError):
                    continue
                if v > 0:
                    out[i, j, ids[k]] = np.log2(v)
    book.close()
    return out


def verify(folder):
    scores = json.loads((folder / "scores.json").read_text())
    forecasts = dict(np.load(folder / "forecasts.npz"))
    roster = pd.read_csv(folder / "cohort.tsv", sep="\t")
    src = dict(np.load(folder / "source.npz"))
    out = {}
    for lab in LABS:
        case = roster[(roster.panel == lab) & ~roster.cal]
        q = dict(np.load(folder / (lab + ".npz")))
        frozen = np.load(folder / (lab + "_held.npz"))
        native = original(folder, lab, case.label.tolist(), q["target"])
        np.testing.assert_allclose(
            native, frozen["runs"], atol=1e-8, rtol=0, equal_nan=True
        )
        physical = np.nanmedian(native, 1)
        availability = np.any(
            [np.isfinite(q[s][~q["cal"]]) for s in ("CCLE", "ProCan")], axis=0
        )
        valid = availability & np.isfinite(physical) & (np.isfinite(q["y"]).sum(0) >= 4)
        scale = np.maximum(np.nanstd(q["y"].astype(np.float64), axis=0), 0.2)
        names = sorted(scores["sites"][lab]["mae"])
        loss = np.asarray(
            [
                np.mean(
                    np.abs(forecasts[lab + "__" + n] - physical) / scale,
                    axis=1,
                    where=valid,
                )
                for n in names
            ]
        )
        expected = np.array([scores["sites"][lab]["mae"][n] for n in names])
        np.testing.assert_allclose(loss.mean(1), expected, atol=2e-6)
        np.testing.assert_allclose(
            pooled_stack(src, q),
            forecasts[lab + "__direct_stack_pooled"],
            rtol=3e-6,
            atol=2e-5,
        )
        actual = names[int(loss.mean(1).argmin())]
        # Identical implementations are retained in the main scoreboard. Count
        # exact duplicates once for attribution of the numerical winner.
        unique = []
        aliases = {}
        for j in np.argsort(loss.mean(1)):
            for idx in unique:
                if np.allclose(loss[j], loss[idx], rtol=0, atol=1e-7):
                    aliases[names[j]] = names[idx]
                    break
            else:
                unique.append(j)
        report = confidence(
            [loss[unique]], [names[j] for j in unique], 63721, actual, ()
        )
        out[lab] = dict(
            max_mae_delta=float(abs(loss.mean(1) - expected).max()),
            deployable_verified=True,
            unique_score_vectors=len(unique),
            equivalent=aliases,
            winner=actual,
            next=report["best"],
            gain=report["gain"],
            ci_reselected=report["ci_reselected"],
            ci_fixed=report["fixed"][report["best"]]["ci"],
        )
    (folder / "verification.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        verify(a.folder)

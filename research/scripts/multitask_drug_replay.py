"""Re-read the original receiving workbooks and audit the cross-laboratory drug forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy import special

from multitask_drug import checksum, historical_inputs, mean_rank


def read_receiving(source, metadata, receiver):
    models = receiver["models"].tolist()
    mapping = metadata.set_index("ModelID").loc[models, "SangerModelID"]
    donors = {s: i for i, s in enumerate(mapping)}
    drugs = {int(d): i for i, d in enumerate(receiver["targets"])}
    values = np.zeros((len(donors), len(drugs)))
    count = np.zeros_like(values, int)
    book = openpyxl.load_workbook(source, read_only=True, data_only=True)
    sheet = book.active
    sheet.reset_dimensions()
    rows = iter(sheet.values)
    header = next(rows)
    model, drug, auc = [header.index(k) for k in ("SANGER_MODEL_ID", "DRUG_ID", "AUC")]
    for row in rows:
        i = donors.get(row[model])
        j = drugs.get(row[drug])
        if i is not None and j is not None and row[auc] is not None:
            values[i, j] += float(row[auc])
            count[i, j] += 1
    book.close()
    return np.divide(values, count, out=np.full_like(values, np.nan), where=count > 0)


def replay(root, replication=False):
    base = root.parent if replication else root
    release = "gdsc1" if replication else "gdsc2"
    x = np.load(root / "held_pilots.npz")
    h = np.load(root / "history.npz")
    meta = pd.read_csv(base / "source/model.csv", keep_default_na=False)
    direct = read_receiving(root / "source" / f"{release}.xlsx", meta, x)
    frozen = np.load(root / "held_outcomes.npz")["Y"]
    np.testing.assert_allclose(direct, frozen, rtol=0, atol=5e-14)
    bank = np.load(root / "predictions.npz")
    report = json.loads((root / "scores.json").read_text())
    for name in bank.files:
        error = float(
            np.mean(
                [
                    np.mean(np.abs(row[np.isfinite(a)] - a[np.isfinite(a)]))
                    for row, a in zip(bank[name], direct)
                ]
            )
        )
        if abs(report["scores"][name]["mae"] - error) > 5e-14:
            raise ValueError(f"Raw workbook cannot reproduce {name}")
    baseline = np.nanmedian(h["Y"], axis=0)
    train, test = historical_inputs(h["X"], x["X"])
    u = np.median(train, axis=1)
    unew = np.median(test, axis=1)
    one_axis = {}
    for name in ("raw", "logit"):
        for alpha in (1, 16):
            p = np.empty_like(direct)
            for j in range(len(baseline)):
                take = np.isfinite(h["Y"][:, j])
                v = h["Y"][take, j]
                a = u[take]
                if name == "logit":
                    v = special.logit(np.clip(v, 1e-4, 1 - 1e-4))
                ac = a - a.mean()
                slope = np.dot(ac, v - v.mean()) / (alpha + np.dot(ac, ac))
                pred = v.mean() + slope * (unew - a.mean())
                p[:, j] = special.expit(pred) if name == "logit" else np.clip(pred, 0, 1)
            one_axis[f"one_axis_{name}_{alpha}"] = p

    def centered(matrix):
        v = np.where(np.isfinite(direct), matrix - baseline, np.nan)
        return v - np.nanmedian(v, axis=1, keepdims=True)

    def errors(matrix):
        return np.nanmean(np.abs(matrix - direct), axis=1)

    raw = np.stack([errors(v) for v in one_axis.values()])
    seed = np.random.default_rng(4137)
    sample = seed.integers(len(direct), size=(3000, len(direct)))
    if set(one_axis) & set(bank.files):
        raise ValueError("One-axis models and frozen forecasts must have unique identifiers")
    rows = {}
    for name, values in list(one_axis.items()) + [(n, bank[n]) for n in bank.files]:
        er = errors(values)
        delta = raw[:, sample].mean(axis=-1).min(axis=0) - er[sample].mean(axis=1)
        rows[name] = {
            "mae": float(er.mean()),
            "rank": mean_rank(values, direct),
            "drug_specific_rank": mean_rank(centered(values), centered(direct)),
            "gain_vs_best_one_axis": float(raw.mean(axis=1).min() - er.mean()),
            "gain_ci95": np.quantile(delta, [0.025, 0.975]).tolist(),
        }
    result = {
        "workbook_sha256": checksum(root / "source" / f"{release}.xlsx"),
        "independently_reproduced_forecasts": len(bank.files),
        "verified_source_values": int(np.isfinite(direct).sum()),
        "verified_missingness": True,
        "one_axis_and_residuals": rows,
    }
    (root / "replay.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["verified_source_values"], "raw AUCs and", len(bank.files), "methods verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--replication", action="store_true")
    args = parser.parse_args()
    replay(args.root, args.replication)

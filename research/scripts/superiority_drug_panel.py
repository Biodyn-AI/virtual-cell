"""Design a chemically disjoint 16-drug panel against historical paired PRISM outcomes."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd

from multitask_drug import hash_id, historical_inputs, match_donors


def eligible_chemicals(mapping, targets):
    fields = [key for key in mapping if key.endswith("inchikey")]
    rows = mapping.to_dict("records")
    banned = set()
    candidates = {}
    for row in rows:
        key = row["inchikey"].split("-")[0]
        if key in targets:
            banned.update(
                re.findall(r"([A-Z]{14})-", ";".join(row[col] for col in fields))
            )
    for row in rows:
        key = row["inchikey"].split("-")[0]
        alternatives = set(
            re.findall(r"([A-Z]{14})-", ";".join(row[col] for col in fields))
        )
        for text in row["ctrp2_master_cpd_id"].split(";"):
            if text.isdigit():
                candidates.setdefault(int(text), set()).add(
                    key
                    if re.fullmatch("[A-Z]{14}", key) and not alternatives & banned
                    else "excluded"
                )
    return {
        i: next(iter(keys))
        for i, keys in candidates.items()
        if len(keys) == 1 and "excluded" not in keys
    }


def source_panel(reference, study):
    # Both assays report AUC for distinct drugs. Match the precise historical and receiving cell IDs.
    archived = study / "prism"
    roster = pd.read_table(archived / "roster.tsv")
    h = np.load(archived / "history.npz")
    mapping = pd.read_csv(
        reference / "source/drug-name-map.csv", dtype=str, keep_default_na=False
    )
    allowed = eligible_chemicals(mapping, set(h["targets"]))
    with zipfile.ZipFile(reference / "replication/source/ctrp20.zip") as z:
        cells = pd.read_table(z.open("v20.meta.per_cell_line.txt"))
        exps = pd.read_table(z.open("v20.meta.per_experiment.txt"))
        response = pd.read_table(
            z.open("v20.data.curves_post_qc.txt"),
            usecols=["experiment_id", "master_cpd_id", "area_under_curve"],
        )
    exps = exps[exps.snp_fp_status == "SNP-matched-reference"]
    cells = cells[cells.master_ccl_id.isin(exps.master_ccl_id)].rename(
        columns={"master_ccl_id": "index_ccl"}
    )
    cells = cells.assign(snp_fp_status="SNP-matched-reference")
    meta = pd.read_csv(reference / "source/model.csv", keep_default_na=False)
    lines = match_donors(
        meta.assign(SangerModelID=meta.ModelID), cells, set(roster.ModelID)
    )
    data = response[response.master_cpd_id.isin(set(allowed) | set(h["pilots"]))].merge(
        exps[["experiment_id", "master_ccl_id"]].drop_duplicates(),
        on="experiment_id",
        validate="many_to_one",
    )
    panel = data.pivot_table(
        index="master_ccl_id", columns="master_cpd_id", values="area_under_curve"
    )
    index = lines.set_index("ModelID").index_ccl.reindex(roster.ModelID)
    if index.isna().any():
        raise ValueError("A physical model was lost during the join")
    panel = panel.reindex(index.to_numpy())
    rows = roster.split.eq("history").to_numpy()
    coverage = panel.iloc[rows].count()
    eligible = sorted(
        [k for k in panel if k in allowed and coverage[k] >= 0.75 * rows.sum()],
        key=lambda k: (-coverage[k], k),
    )
    seen = set()
    selected = []
    for k in eligible:
        if allowed[k] not in seen:
            selected.append(k)
            seen.add(allowed[k])
    pool = selected[:128]
    if len(pool) < 16:
        raise ValueError("Insufficient independent molecular chemistries")
    np.testing.assert_allclose(
        panel.loc[:, h["pilots"]].to_numpy()[rows], h["X"], equal_nan=True
    )
    return roster, panel, np.array(pool)


def residual_scores(x, y, tissue, selected, keep, test):
    t = (tissue[:, None] == np.unique(tissue)).astype(float)
    design = np.column_stack((np.ones(len(x)), t, x[:, selected]))
    reg = np.r_[1e-8, np.repeat(4.0, t.shape[1]), np.repeat(16.0, len(selected))]
    centered = np.nan_to_num(y - np.nanmedian(y[keep], axis=0))
    train = design[keep]
    projection = np.linalg.solve(train.T @ train + np.diag(reg), train.T)
    bx = projection @ x[keep]
    by = projection @ centered[keep]
    rx = x[keep] - train @ bx
    ry = centered[keep] - train @ by
    weights = (rx.T @ ry) / ((rx**2).sum(axis=0)[:, None] + 16.0)
    base = y[test] - np.nanmedian(y[keep], axis=0) - design[test] @ by
    query = x[test] - design[test] @ bx
    terms = np.where(np.isfinite(base), 1.0, 0.0)
    # Evaluate all possible next measurements on exactly the same validation observations.
    value = np.empty(x.shape[1])
    for j in range(0, len(value), 16):
        residual = (
            base[:, None, :] - query[:, j : j + 16, None] * weights[None, j : j + 16, :]
        )
        per_patient = np.nansum(abs(residual), axis=2) / np.maximum(
            1, terms.sum(axis=1, keepdims=True)
        )
        value[j : j + 16] = per_patient.mean(axis=0)
    return value


def greedy(x, y, tissue, groups, crossfit):
    folds = np.zeros(len(groups), int)
    folds[np.argsort([hash_id(g) for g in groups])] = np.arange(len(groups)) % 4
    selected = []
    for i in range(16):
        if crossfit:
            losses = np.mean(
                [
                    residual_scores(x, y, tissue, selected, folds != f, folds == f)
                    for f in range(4)
                ],
                axis=0,
            )
        else:
            all_rows = np.ones(len(x), bool)
            losses = residual_scores(x, y, tissue, selected, all_rows, all_rows)
        losses[selected] = np.inf
        selected.append(int(np.argmin(losses)))
    return selected


def panels(reference, study):
    roster, measurements, ids = source_panel(reference, study)
    current = study / "prism"
    folder = study / "panel"
    folder.mkdir(exist_ok=True)
    with np.load(current / "history.npz") as history:
        hist = roster.split.eq("history").to_numpy()
        x = measurements[ids].to_numpy()[hist]
        z, _ = historical_inputs(x, x)
        groups = history["patients"]
        tissue = history["tissues"]
        yy = history["Y"]
        target = history["targets"]
        variability = np.nanstd(yy, axis=0)
        mini = []
        for split in np.array_split(np.argsort(variability, kind="stable"), 4):
            mini += sorted(
                split,
                key=lambda i: hashlib.sha256(
                    ("panel-v1" + str(target[i])).encode()
                ).digest(),
            )[:24]
        y = yy[:, mini]
        # Pivot features by residual variance after scaling by the historical typical raw dispersion.
        qr = np.nan_to_num(x - np.nanmean(x, axis=0))
        unsupervised = []
        for _ in range(16):
            choice = int(np.argmax((qr**2).sum(axis=0)))
            unsupervised.append(choice)
            direction = qr[:, choice] / np.linalg.norm(qr[:, choice])
            qr -= np.outer(direction, direction @ qr)
        all_rows = np.ones(len(x), bool)
        marginal = residual_scores(z, y, tissue, [], all_rows, all_rows)
        subsets = {
            "original": history["pilots"],
            "coverage": ids[:16],
            "qr": ids[unsupervised],
            "marginal": ids[np.argsort(marginal)[:16]],
            "supervised_train": ids[greedy(z, y, tissue, groups, False)],
            "supervised_cv": ids[greedy(z, y, tissue, groups, True)],
        }
        save = {}
        for key, panel in subsets.items():
            dest = folder / key
            dest.mkdir(exist_ok=True)
            for split in ("history", "test", "reserve", "combined"):
                original = np.load(current / (split + ".npz"))
                index = (
                    pd.Series(np.arange(len(roster)), index=roster.PatientID)
                    .reindex(original["patients"])
                    .to_numpy()
                )
                fields = dict(original)
                fields["X"] = measurements[panel].to_numpy()[index]
                fields["pilots"] = panel
                np.savez_compressed(dest / (split + ".npz"), **fields)
            save[key] = [int(i) for i in panel]
        (folder / "selection.json").write_text(
            json.dumps(
                dict(
                    candidate_compounds=len(ids),
                    historical_targets=len(mini),
                    selected=save,
                ),
                indent=2,
            )
            + "\n"
        )
        print("Source pool", len(ids), ", panels", save, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("study", type=Path)
    a = p.parse_args()
    panels(a.reference, a.study)

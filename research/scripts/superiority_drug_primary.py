"""Prepare physically separate primary PRISM pilots for new secondary-assay donor families."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd

from multitask_drug import historical_inputs
from superiority_drug_data import disjoint_prism, source_matrix
from superiority_drug_panel import greedy


def prepare(reference, study):
    prism = study / "prism"
    raw = study / "source"
    out = study / "primary"
    out.mkdir(exist_ok=True)
    old = pd.read_table(prism / "roster.tsv")
    prior = np.load(prism / "history.npz")
    meta = pd.read_csv(reference / "source/model.csv", keep_default_na=False)
    first = pd.read_csv(raw / "primary-screen-cell-line-info.csv")
    second = pd.read_csv(raw / "secondary-screen-cell-line-info.csv")

    def passed(df):
        df = df.loc[df.passed_str_profiling.eq(True) & df.depmap_id.notna()]
        return set(df.loc[~df.depmap_id.duplicated(keep=False), "depmap_id"])

    matched = meta.loc[
        meta.ModelID.isin(passed(first) & passed(second)) & meta.PatientID.ne("")
    ]
    history = old[old.split.eq("history")][
        ["PatientID", "ModelID", "OncotreeLineage"]
    ].merge(matched[["PatientID", "ModelID"]], validate="one_to_one")
    reserve = old[old.split.eq("reserve")][
        ["PatientID", "ModelID", "OncotreeLineage"]
    ].merge(matched[["PatientID", "ModelID"]], validate="one_to_one")
    fresh = (
        matched[~matched.PatientID.isin(old.PatientID)]
        .sort_values("ModelID")
        .drop_duplicates("PatientID")[["PatientID", "ModelID", "OncotreeLineage"]]
    )
    roster = pd.concat(
        [
            history.assign(split="history"),
            fresh.assign(split="fresh"),
            reserve.assign(split="reserve"),
        ],
        ignore_index=True,
    )
    axes = prior["targets"]
    mapping = pd.read_csv(
        reference / "source/drug-name-map.csv", dtype=str, keep_default_na=False
    )
    fields = [key for key in mapping if key.endswith("inchikey")]
    banned = set()
    for row in mapping[mapping.inchikey.str.split("-").str[0].isin(axes)].to_dict(
        "records"
    ):
        banned.update(re.findall(r"([A-Z]{14})-", ";".join(row[col] for col in fields)))
    clean = disjoint_prism(mapping, set())
    invalid_codes = set()
    for row in mapping.to_dict("records"):
        if (
            set(re.findall(r"([A-Z]{14})-", ";".join(row[col] for col in fields)))
            & banned
        ):
            invalid_codes.update(row["prism_broad_id"].split(";"))
    annotation = pd.read_csv(
        raw / "primary-screen-replicate-collapsed-treatment-info.csv"
    )
    annotation = annotation[
        annotation.screen_id.eq("HTS") & np.isclose(annotation.dose, 2.5)
    ].copy()
    eligibility = annotation.broad_id.map(clean).notna() & ~annotation.broad_id.isin(
        invalid_codes
    )
    annotation = annotation[eligibility].assign(
        key=annotation.loc[eligibility, "broad_id"].map(clean)
    )
    source = pd.read_csv(
        raw / "primary-screen-replicate-collapsed-logfold-change.csv", index_col=0
    )
    source = source.reindex(roster.ModelID)
    hist = roster.split.eq("history").to_numpy()
    cols = [code for code in annotation.column_name if code in source.columns]
    coverage = source[cols].iloc[hist].count()
    keys = annotation.set_index("column_name").key.to_dict()
    order = sorted(
        [x for x in cols if coverage[x] >= 0.75 * hist.sum()],
        key=lambda c: (-coverage[c], c),
    )
    unique = []
    seen = set()
    for c in order:
        if keys[c] not in seen:
            unique.append(c)
            seen.add(keys[c])
    pool = np.array(unique[:128])
    if len(pool) < 16:
        raise ValueError("Too few unique historical chemistries")
    y = source_matrix(
        reference, study, "prism", roster.loc[hist, "ModelID"], axes
    ).to_numpy()
    observed = np.isfinite(y).any(axis=1)
    # A model with no recorded receiving response cannot train a response map.
    keep = np.ones(len(roster), bool)
    keep[np.flatnonzero(hist)[~observed]] = False
    roster = roster.loc[keep].reset_index(drop=True)
    source = source.iloc[keep]
    hist = roster.split.eq("history").to_numpy()
    y = y[observed]
    x = source[pool].to_numpy()[hist]
    z, _ = historical_inputs(x, x)
    groups = roster.loc[hist, "PatientID"].to_numpy(str)
    tissue = roster.loc[hist, "OncotreeLineage"].to_numpy(str)
    mini = []
    for group in np.array_split(np.argsort(np.nanstd(y, axis=0), kind="stable"), 4):
        mini += sorted(
            group,
            key=lambda i: hashlib.sha256(("panel-v1" + str(axes[i])).encode()).digest(),
        )[:24]
    qr = np.nan_to_num(x - np.nanmean(x, axis=0))
    pivot = []
    for _ in range(16):
        choice = int(np.argmax((qr**2).sum(axis=0)))
        pivot.append(choice)
        d = qr[:, choice] / np.linalg.norm(qr[:, choice])
        qr -= np.outer(d, d @ qr)
    choices = {
        "supervised_cv": greedy(z, y[:, mini], tissue, groups, True),
        "supervised_train": greedy(z, y[:, mini], tissue, groups, False),
        "qr": pivot,
    }
    roster.to_csv(out / "roster.tsv", sep="\t", index=False)
    for name, pick in choices.items():
        dest = out / name
        dest.mkdir(exist_ok=True)
        for label in ("history", "fresh", "reserve", "combined"):
            mask = (
                roster.split.ne("history")
                if label == "combined"
                else roster.split.eq(label)
            )
            a = dict(
                X=source[pool[pick]].to_numpy()[mask],
                patients=roster.loc[mask, "PatientID"].to_numpy(str),
                tissues=roster.loc[mask, "OncotreeLineage"].to_numpy(str),
                models=roster.loc[mask, "ModelID"].to_numpy(str),
                assay_ids=roster.loc[mask, "ModelID"].to_numpy(str),
                pilots=pool[pick],
                targets=axes,
            )
            if label == "history":
                a["Y"] = y
            np.savez_compressed(dest / (label + ".npz"), **a)
    selections = {k: pool[v].tolist() for k, v in choices.items()}
    (out / "selection.json").write_text(json.dumps(selections, indent=2) + "\n")
    print(roster.groupby("split").size().to_dict(), len(axes), len(pool), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("study", type=Path)
    a = p.parse_args()
    prepare(a.reference, a.study)

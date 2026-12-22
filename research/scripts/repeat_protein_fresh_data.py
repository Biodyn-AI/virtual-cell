"""Assemble untouched Guo SWATH and Lawrence iBAQ cohorts without loading held response columns."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
from repeat_protein_atlas_data import atlases
from repeat_protein_data import external, gene_map, sources, token
from superiority_protein_external import normal_name


LABS = ("Lawrence", "Guo")
ASSAYS = {"Guo": ("D", 0), "Lawrence": ("TableS1", 3)}


def sample_label(lab, column):
    match = (
        re.fullmatch(r"[A-Za-z]+_(.+)_[ab]", column)
        if lab == "Guo"
        else re.fullmatch(r"(.+) (?:1st|2nd) replicate", column)
    )
    return match.group(1) if match else None


def accession(lab, value):
    if not isinstance(value, str):
        return None
    if lab == "Guo":
        return value if re.fullmatch(r"[A-Z0-9]+", value) else None
    match = re.match(r"^>sp\|([A-Z0-9]+)\|", value)
    return match.group(1) if match else None


def native(folder, lab, labels=None, targets=None):
    """Metadata-only mode never materializes any intensity column."""
    sheet, header = ASSAYS[lab]
    path = folder / "source" / (lab.lower() + "_mmc2.xlsx")
    params = dict(sheet_name=sheet, header=header)
    cols = pd.read_excel(path, nrows=0, **params).columns
    id_col = cols[0]
    if labels is None:
        ids = (
            pd.read_excel(path, usecols=[0], **params)
            .iloc[:, 0]
            .map(lambda v: accession(lab, v))
            .dropna()
        )
        return [s for c in cols if (s := sample_label(lab, c)) is not None], set(
            ids[~ids.duplicated(keep=False)]
        )
    wanted = set(labels)
    raw = pd.read_excel(
        path,
        usecols=[c for c in cols if c == id_col or sample_label(lab, c) in wanted],
        **params,
    )
    raw[id_col] = raw[id_col].map(lambda v: accession(lab, v))
    raw = (
        raw.dropna(subset=[id_col])
        .drop_duplicates(id_col, keep=False)
        .set_index(id_col)
        .reindex(targets)
    )
    samples = []
    for label in labels:
        runs = (
            raw[[c for c in raw if sample_label(lab, c) == label]]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(float)
        )
        if runs.shape[1] != 2:
            raise ValueError(f"{lab} {label} has {runs.shape[1]} replicates")
        samples.append(runs.T)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.asarray(samples)
        return np.log2(np.where(values > 0, values, np.nan))


def prepare(volume, folder, exclude=()):
    old, prior, dep = sources(volume)
    meta = pd.read_csv(old / "Model.csv").set_index("ModelID")
    meta = meta[(meta.ModelType == "Cell Line") & meta.EngineeredModel.isna()].dropna(
        subset=["PatientID", "OncotreeLineage"]
    )
    transcript = dep / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    header = pd.read_csv(transcript, nrows=0).columns
    symbols = pd.Index([g.split(" (")[0] for g in header])
    mapping = gene_map(prior, set(symbols[~symbols.duplicated(keep=False)]))
    lookup = defaultdict(set)
    for model, r in meta.iterrows():
        for label in (
            r.CellLineName,
            r.StrippedCellLineName,
            str(r.CCLEName).split("_")[0],
        ):
            if pd.notna(label):
                lookup[normal_name(label)].add(model)
    atlas = atlases(old, meta)
    measured = set().union(*(set(x.index) for x in atlas.values()))
    hasRNA = set(pd.read_csv(transcript, usecols=[0]).iloc[:, 0])
    rows = []
    excluded = set()
    assays = []
    unmatched = {}
    for lab in LABS:
        labels, ids = native(folder, lab)
        assays.append(ids)
        unmatched[lab] = []
        for label in sorted(set(labels)):
            matches = lookup.get(normal_name(label), set())
            excluded.update(meta.loc[list(matches), "PatientID"])
            if len(matches) == 1 and (m := next(iter(matches))) in measured & hasRNA:
                rows.append(
                    dict(
                        panel=lab, label=label, model=m, family=meta.at[m, "PatientID"]
                    )
                )
            else:
                unmatched[lab].append(label)
    roster = pd.DataFrame(rows).drop_duplicates(["panel", "family"], keep=False)
    roster = roster.drop_duplicates("family", keep="first").copy()
    roster["order"] = [token(l + "/" + f) for l, f in zip(roster.panel, roster.family)]
    roster = roster.sort_values(["panel", "order"])
    roster["cal"] = False
    for _, view in roster.groupby("panel"):
        roster.loc[view.index[: min(12, len(view) // 2)], "cal"] = True
    old_roster = pd.read_csv(folder.parent / "cohort.tsv", sep="\t")
    dev = old_roster[
        old_roster.model.isin(measured & hasRNA) & ~old_roster.family.isin(excluded)
    ].copy()
    # Restrict the large discovery cohorts to profiles with independent families
    # from both the historical transfer panels and the new receiving sites.
    excluded_from_source = excluded | set(dev.family)
    for m in set(dev.model):
        excluded_from_source.add(meta.at[m, "PatientID"])
    training = (
        meta.loc[
            meta.index.isin(measured & hasRNA)
            & ~meta.PatientID.isin(excluded_from_source)
        ]
        .sort_index()
        .drop_duplicates("PatientID")
    )
    targets = set(mapping).intersection(*assays)
    for v in atlas.values():
        sub = v.loc[v.index.intersection(training.index)]
        targets &= set(sub.columns[sub.notna().mean() >= 0.60])
    targets = sorted(targets.difference(exclude), key=token)[:1536]
    genes = [mapping[p] for p in targets]
    wanted = set(genes)
    rr = pd.read_csv(
        transcript,
        usecols=[c for c, s in zip(header, symbols) if c == header[0] or s in wanted],
        index_col=0,
    )
    rr.columns = [g.split(" (")[0] for g in rr.columns]
    rr = rr[genes]

    def features(ids):
        out = dict(
            target=np.array(targets),
            families=meta.loc[ids].PatientID.to_numpy(str),
            models=np.array(ids, dtype=str),
            rna=rr.loc[ids].to_numpy("f4"),
        )
        for site, v in atlas.items():
            out[site] = v.reindex(index=ids, columns=targets).to_numpy("f4")
        return out

    np.savez_compressed(folder / "source.npz", **features(training.index))
    for lab, view in dev.groupby("panel"):
        yy = external(prior, lab, view.label.tolist(), targets)
        np.savez_compressed(
            folder / ("dev_" + lab + ".npz"),
            **features(view.model.tolist()),
            y=yy.astype("f4"),
        )
    for lab, view in roster.groupby("panel"):
        cal = view.cal.to_numpy(bool)
        runs = native(folder, lab, view.loc[view.cal, "label"].tolist(), targets)
        np.savez_compressed(
            folder / (lab + ".npz"),
            **features(view.model.tolist()),
            cal=cal,
            **({"runs": runs.astype("f4")} if len(exclude) else {}),
            y=np.nanmedian(runs, axis=1).astype("f4"),
        )
    roster.to_csv(folder / "cohort.tsv", sep="\t", index=False)
    dev.to_csv(folder / "development.tsv", sep="\t", index=False)
    info = dict(
        targets=len(targets),
        source_families=len(training),
        prior_transfer=dev.groupby("panel").size().to_dict(),
        new_labs=roster.groupby("panel")
        .agg(donors=("family", "size"), cal=("cal", "sum"))
        .T.to_dict(),
        unmatched=unmatched,
    )
    (folder / "roster.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("volume", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prepare(a.volume, a.folder)

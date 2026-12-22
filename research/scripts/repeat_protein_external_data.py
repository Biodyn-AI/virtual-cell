"""Access metadata and designated readouts for the independent breast and colorectal studies."""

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

LABS = ("Kalocsay", "Wang")
BREAST = "merged_protein_data_normalized_unscaled.csv"
COLON = "colon_mmc1.xls"


def breast_accession(s):
    if not isinstance(s, str):
        return None
    m = re.fullmatch(r"sp\|([A-Z0-9]+)\|[A-Z0-9_]+", s)
    return m.group(1) if m else None


def ratios(x, kind):
    if kind == "published":
        return x
    if kind != "log2-positive":
        raise ValueError(kind)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log2(np.where(x > 0, x, np.nan))


def sample(column):
    return re.sub(r" \(repeat(?: \d+)?\)$", "", column)


def registry(folder):
    source = folder / "source"
    b = pd.read_csv(source / BREAST, usecols=["ProteinId", "GeneSymbol"])
    b["accession"] = b.ProteinId.map(breast_accession)
    b = b.dropna(subset=["accession", "GeneSymbol"]).drop_duplicates(
        "accession", keep=False
    )
    bcols = pd.read_csv(source / BREAST, nrows=0).columns[3:]
    import xlrd

    book = xlrd.open_workbook(source / COLON, on_demand=True)
    metadata = book.sheet_by_name("Table 1")
    tab = book.sheet_by_name("Table 2")
    number = metadata.nrows - 1
    # Some header names use a documented short alias or punctuation variant.
    aliases = {normal_name(c): c for c in tab.row_values(0)[1 : 1 + number]}
    registered = {}
    for i in range(1, metadata.nrows):
        label, rrid = metadata.row_values(i)[:2]
        short = re.search(r"\(([^()]+)\)$", label)
        key = normal_name(short.group(1) if short else label)
        registered[aliases[key]] = rrid
    names = pd.Index(tab.col_values(0)[1:])
    genes = set(names[~names.duplicated(keep=False)])
    book.release_resources()
    return (
        b.set_index("accession").GeneSymbol.to_dict(),
        sorted(set(sample(c) for c in bcols)),
        registered,
        genes,
    )


def native(folder, lab, labels, axis, genes):
    """Only materialize selected donor columns and target rows in the returned matrix."""
    if lab == "Kalocsay":
        cols = pd.read_csv(folder / "source" / BREAST, nrows=0).columns
        keep = ["ProteinId", *[c for c in cols if sample(c) in labels]]
        df = pd.read_csv(folder / "source" / BREAST, usecols=keep)
        df["accession"] = df.ProteinId.map(breast_accession)
        df = (
            df.dropna(subset=["accession"])
            .drop_duplicates("accession", keep=False)
            .set_index("accession")
            .reindex(axis)
        )
        return np.array(
            [
                np.nanmedian(
                    df[[c for c in cols if sample(c) == label]].to_numpy(float), axis=1
                )
                for label in labels
            ]
        )
    import xlrd

    book = xlrd.open_workbook(folder / "source" / COLON, on_demand=True)
    table = book.sheet_by_name("Table 2")
    names = table.row_values(0)
    df = pd.DataFrame(
        {k: table.col_values(names.index(k))[1:] for k in ["Gene Symbol", *labels]}
    )
    book.release_resources()
    df = (
        df.dropna(subset=["Gene Symbol"])
        .drop_duplicates("Gene Symbol", keep=False)
        .set_index("Gene Symbol")
        .reindex(genes)
    )
    return df[labels].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float).T


def prepare(volume, folder):
    old, prior, dep = sources(volume)
    base = folder.parent
    meta = pd.read_csv(old / "Model.csv").set_index("ModelID")
    meta = meta[(meta.ModelType == "Cell Line") & meta.EngineeredModel.isna()].dropna(
        subset=["PatientID", "OncotreeLineage"]
    )
    transcript = dep / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    header = pd.read_csv(transcript, nrows=0).columns
    symbols = pd.Index([g.split(" (")[0] for g in header])
    mapping = gene_map(prior, set(symbols[~symbols.duplicated(keep=False)]))
    lookup = defaultdict(set)
    rrids = defaultdict(set)
    for m, r in meta.iterrows():
        for label in (
            r.CellLineName,
            r.StrippedCellLineName,
            str(r.CCLEName).split("_")[0],
        ):
            if pd.notna(label):
                lookup[normal_name(label)].add(m)
        if pd.notna(r.RRID):
            rrids[str(r.RRID)].add(m)
    atlas = atlases(old, meta)
    measured = set().union(*(set(x.index) for x in atlas.values()))
    hasRNA = set(pd.read_csv(transcript, usecols=[0]).iloc[:, 0])
    brake, labels, wang, wang_genes = registry(folder)
    rows = []
    excluded = set()
    unmatched = defaultdict(list)
    for lab, registered in (("Kalocsay", labels), ("Wang", wang)):
        lineage = "Breast" if lab == "Kalocsay" else "Bowel"
        for label in registered:
            matches = lookup.get(normal_name(label), set())
            if lab == "Wang":
                physical = rrids.get(wang[label], set()) | rrids.get(
                    "RRID:" + wang[label], set()
                )
                if physical:
                    matches = physical
            matches = {m for m in matches if meta.at[m, "OncotreeLineage"] == lineage}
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
    if roster.family.duplicated().any():
        raise ValueError("A donor appears at both new labs")
    roster["order"] = [token(l + "/" + f) for l, f in zip(roster.panel, roster.family)]
    roster = roster.sort_values(["panel", "order"])
    roster["cal"] = False
    for _, group in roster.groupby("panel"):
        roster.loc[group.index[: min(12, len(group) // 2)], "cal"] = True
    old_roster = pd.read_csv(base / "cohort.tsv", sep="\t")
    dev = old_roster[
        old_roster.model.isin(measured & hasRNA) & ~old_roster.family.isin(excluded)
    ].copy()
    # Previous-study development labels may be used for learning source
    # transfer reliability, but never for one of the new receiving families.
    training = (
        meta.loc[
            meta.index.isin(measured & hasRNA)
            & ~meta.PatientID.isin(excluded | set(dev.family))
        ]
        .sort_index()
        .drop_duplicates("PatientID")
    )
    axis = set(np.load(base / "new_labs/source.npz")["target"]) | set(
        np.load(base / "robust/source.npz")["target"]
    )
    axis = {
        p
        for p in axis
        if p in mapping and brake.get(p) == mapping[p] and mapping[p] in wang_genes
    }
    for v in atlas.values():
        sub = v.loc[v.index.intersection(training.index)]
        axis &= set(sub.columns[sub.notna().mean() >= 0.60])
    axis = sorted(axis, key=token)
    genes = [mapping[p] for p in axis]
    wanted = set(genes)
    rna = pd.read_csv(
        transcript,
        usecols=[c for c, k in zip(header, symbols) if c == header[0] or k in wanted],
        index_col=0,
    )
    rna.columns = [c.split(" (")[0] for c in rna.columns]
    rna = rna[genes]

    def features(ids):
        out = dict(
            target=np.array(axis),
            genes=np.array(genes),
            families=meta.loc[ids].PatientID.to_numpy(str),
            models=np.array(ids, dtype=str),
            rna=rna.loc[ids].to_numpy("f4"),
        )
        for site, v in atlas.items():
            out[site] = v.reindex(index=ids, columns=axis).to_numpy("f4")
        return out

    np.savez_compressed(folder / "source.npz", **features(training.index))
    for lab, group in dev.groupby("panel"):
        y = external(prior, lab, group.label.tolist(), axis)
        np.savez_compressed(
            folder / ("dev_" + lab + ".npz"),
            **features(group.model.tolist()),
            y=y.astype("f4"),
        )
    scale = {}
    for lab, group in roster.groupby("panel"):
        c = group.cal.to_numpy(bool)
        raw = native(folder, lab, group.loc[group.cal, "label"].tolist(), axis, genes)
        mode = "published" if lab == "Kalocsay" and np.any(raw < 0) else "log2-positive"
        y = ratios(raw, mode)
        np.savez_compressed(
            folder / (lab + ".npz"),
            **features(group.model.tolist()),
            cal=c,
            y=y.astype("f4"),
        )
        scale[lab] = dict(
            transform=mode,
            cal_size=int(c.sum()),
            held_size=int((~c).sum()),
            raw_cal_positive=int((raw > 0).sum()),
            raw_cal_negative=int((raw < 0).sum()),
            raw_cal_zero=int((raw == 0).sum()),
            cal_raw_median=float(np.nanmedian(raw)),
        )
    roster.to_csv(folder / "cohort.tsv", sep="\t", index=False)
    dev.to_csv(folder / "development.tsv", sep="\t", index=False)
    info = dict(
        proteins=len(axis),
        labs=scale,
        source_families=len(training),
        historical_dev=dev.groupby("panel").size().to_dict(),
        unmatched=dict(unmatched),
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

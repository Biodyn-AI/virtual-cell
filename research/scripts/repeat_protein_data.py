"""Form a protein-anchor experiment without exposing held target abundances to fitting."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import warnings

import numpy as np
import openpyxl
import pandas as pd

from superiority_protein_external import normal_name, observed


def token(text):
    return hashlib.sha256(("repeat-protein-v1/" + str(text)).encode()).hexdigest()


def sources(volume):
    a = volume / "analyses"
    return (
        a / "2026-12-05-multitask-protein/source",
        a / "2026-12-06-superiority-protein",
        volume / "source-archives/organoid-fitness-published/depmap24q4",
    )


def frejno_metadata(book, panel):
    rows = book["Annotation " + panel + " Trypsin"].values
    header = list(next(rows))
    pos = header.index("Majority protein IDs")
    labels = pd.Index([r[pos] for r in rows if isinstance(r[pos], str)])
    return (
        set(labels[~labels.duplicated(keep=False)]),
        list(next(book[panel + " Trypsin"].values))[1:],
    )


def get_roster(old, prior, meta, available):
    shi = pd.read_excel(
        prior / "eligibility/shi_cells.xlsx", sheet_name="Cell line Category"
    )
    lookup = defaultdict(set)
    for model, r in meta.iterrows():
        for label in (
            r.CellLineName,
            r.StrippedCellLineName,
            str(r.CCLEName).split("_")[0],
        ):
            if pd.notna(label):
                lookup[normal_name(label)].add(model)
    rows = []
    excluded = set()

    def assign(panel, label, models):
        excluded.update(meta.loc[list(models), "PatientID"])
        if len(models) == 1 and next(iter(models)) in available:
            m = next(iter(models))
            rows.append(
                (
                    panel,
                    label,
                    m,
                    meta.at[m, "PatientID"],
                    meta.at[m, "OncotreeLineage"],
                )
            )

    for label, m in zip(shi["Cell line"], shi.ModelID):
        if m in meta.index:
            assign("Shi", label, {m})
        else:
            excluded.update(
                meta.loc[list(lookup.get(normal_name(label), set())), "PatientID"]
            )
    book = openpyxl.load_workbook(
        prior / "source/frejno_proteins.xlsx", read_only=True, data_only=True
    )
    assays = {}
    for panel in ("NCI60", "CRC65"):
        assays[panel], labels = frejno_metadata(book, panel)
        for label in labels:
            if label:
                assign(panel, label, lookup.get(normal_name(label), set()))
    book.close()
    shiids = pd.read_excel(
        prior / "eligibility/shi_proteins.xlsx",
        sheet_name="Total proteins",
        usecols=[0],
    )
    ids = shiids.iloc[:, 0]
    assays["Shi"] = set(ids[~ids.duplicated(keep=False)])
    rows = pd.DataFrame(rows, columns=["panel", "label", "model", "family", "tissue"])
    rows = rows.drop_duplicates(["panel", "family"], keep=False)
    rows["hash"] = [token(p + "/" + f) for p, f in zip(rows.panel, rows.family)]
    rows = rows.sort_values("hash").drop_duplicates("family").reset_index(drop=True)
    rows["cal"] = False
    for p, r in rows.groupby("panel"):
        rows.loc[r.index[: min(12, len(r) // 2)], "cal"] = True
    return rows, excluded, assays


def gene_map(prior, rna_names):
    g = (
        pd.read_csv(prior / "source/uniprot_human.tsv", sep="\t")
        .dropna()
        .drop_duplicates("Entry", keep=False)
    )
    g = g[~g["Gene Names (primary)"].duplicated(keep=False)]
    g = g[g["Gene Names (primary)"].isin(rna_names)]
    return dict(zip(g.Entry, g["Gene Names (primary)"]))


def matrices(old, meta, excluded, has_rna):
    c = (
        pd.read_csv(old / "ccle.csv.gz")
        .dropna(subset=["Uniprot_Acc"])
        .drop_duplicates("Uniprot_Acc", keep=False)
        .set_index("Uniprot_Acc")
    )
    names = [k for k in c if re.fullmatch(r".+_TenPx\d+", k)]
    c = c[names].T
    c.index = [k.rsplit("_", 1)[0] for k in c.index]
    c = c[~c.index.duplicated(keep=False)]
    p = pd.read_csv(old / "procan8498.tsv", sep="\t").set_index("Project_Identifier")
    p.columns = [s.split(";")[0] for s in p.columns]
    p = p.loc[:, ~p.columns.duplicated(keep=False)]
    reg = pd.read_csv(old / "procan-metadata.tsv", sep="\t").set_index(
        "Project_Identifier"
    )
    p.index = reg.loc[p.index, "SIDM"]
    p = p[~p.index.duplicated(keep=False)]
    mats = {}
    ids = {}
    for name, tab, key in (("CCLE", c, "CCLEName"), ("ProCan", p, "SangerModelID")):
        m = (
            meta.loc[meta.index.isin(has_rna) & ~meta.PatientID.isin(excluded)]
            .dropna(subset=[key])
            .drop_duplicates(key, keep=False)
        )
        m = m[m[key].isin(tab.index)].sort_index().drop_duplicates("PatientID")
        ids[name] = m
        mats[name] = tab.loc[m[key]].set_axis(m.index)
    common = set(ids["CCLE"].PatientID) & set(ids["ProCan"].PatientID)
    for name in mats:
        # Keep distinct source patients during cross-laboratory model selection.
        keep = [
            f not in common or (int(token(f)[:8], 16) % 2 == 0) == (name == "CCLE")
            for f in ids[name].PatientID
        ]
        mats[name] = mats[name][keep]
        ids[name] = ids[name][keep]
    return mats, ids


def complex_links(path, proteins):
    tab = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    col = next(k for k in tab if "uniprot" in k.lower() and "subunit" in k.lower())
    edges = defaultdict(set)
    for value in tab[col].unique():
        members = set(re.split(r"[;, ]+", value)) & proteins
        if not 2 <= len(members) <= 80:
            continue
        for p in members:
            edges[p].update(members - {p})
    return edges


def choose_axes(source, assays, blocked, mapping, corum):
    shared = set(mapping).intersection(
        *assays.values(), *(set(t.columns) for t in source.values())
    )
    ordered = sorted(shared)
    coverage = np.min(
        [x[ordered].notna().mean().to_numpy() for x in source.values()], axis=0
    )
    anchors = {k for k, c in zip(ordered, coverage) if k in blocked and c >= 0.90}
    targets = {k for k, c in zip(ordered, coverage) if k not in blocked and c >= 0.50}
    neighbors = complex_links(corum, set(ordered))
    coverage_count = defaultdict(int)
    available = sorted(anchors)
    pilot = []
    for i in range(64):
        scores = [
            sum(1 / (1 + coverage_count[t]) ** 2 for t in neighbors[a] & targets)
            for a in available
        ]
        candidate = available.pop(int(np.argmax(scores)))
        pilot.append(candidate)
        for t in neighbors[candidate] & targets:
            coverage_count[t] += 1
    targets = sorted(targets, key=lambda t: (t not in coverage_count, token(t)))[:1536]
    links = np.array([[t in neighbors[a] for t in targets] for a in pilot])
    return pilot, targets, links


def external(prior, panel, labels, accessions):
    if panel != "Shi":
        wb = openpyxl.load_workbook(
            prior / "source/frejno_proteins.xlsx", read_only=True, data_only=True
        )
        try:
            return observed(wb, panel, labels, accessions)
        finally:
            wb.close()
    raw = pd.read_excel(
        prior / "eligibility/shi_proteins.xlsx",
        sheet_name="Total proteins",
        usecols=lambda c: c == "Protein Uniprot ID" or c.rsplit("_", 1)[0] in labels,
    )
    table = (
        raw.drop_duplicates("Protein Uniprot ID", keep=False)
        .set_index("Protein Uniprot ID")
        .reindex(accessions)
    )
    floor = table.min()
    repeated = table.eq(floor, axis=1)
    # A repeated detection floor is common in the source workbook. Only rows on
    # the assay axis being read contribute to its detection, including for pilots.
    table = table.mask(repeated & (repeated.sum() >= max(3, 0.01 * len(table))))
    out = []
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for lab in labels:
            rep = table[[c for c in table if c.rsplit("_", 1)[0] == lab]].to_numpy(
                dtype=float
            )
            if rep.shape[1] == 0:
                raise ValueError(f"No original Shi replicate for {lab}")
            rep = np.where(rep > 0, np.log2(rep), np.nan)
            out.append(np.nanmedian(rep, axis=1))
    return np.array(out)


def prepare(volume, folder):
    old, prior, dep = sources(volume)
    meta = pd.read_csv(old / "Model.csv").set_index("ModelID")
    meta = meta[(meta.ModelType == "Cell Line") & meta.EngineeredModel.isna()].dropna(
        subset=["PatientID", "OncotreeLineage"]
    )
    transcript = dep / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    header = pd.read_csv(transcript, nrows=0).columns
    symbols = [v.split(" (")[0] for v in header]
    unique = set(pd.Index(symbols)[~pd.Index(symbols).duplicated(keep=False)])
    available = set(pd.read_csv(transcript, usecols=[0]).iloc[:, 0])
    registry, excluded, assays = get_roster(old, prior, meta, available)
    source, ids = matrices(old, meta, excluded, available)
    blocked = set(np.load(prior / "tmt/inputs.npz")["target"]) | set(
        np.load(prior / "rppa/inputs.npz")["target"]
    )
    mapping = gene_map(prior, unique)
    pilot, targets, links = choose_axes(
        source, assays, blocked, mapping, folder / "source/human_complexes.tsv"
    )
    genes = [mapping[p] for p in pilot + targets]
    wanted = set(genes)
    rr = pd.read_csv(
        transcript,
        usecols=[v for v, g in zip(header, symbols) if g in wanted or v == header[0]],
        index_col=0,
    )
    rr.columns = [v.split(" (")[0] for v in rr.columns]
    rr = rr[genes]
    shared = dict(pilot=pilot, targets=targets, genes=genes, links=links)
    for name in source:
        x = source[name][pilot].to_numpy("f4")
        z = rr.loc[ids[name].index].to_numpy("f4")
        y = source[name][targets].to_numpy("f4")
        np.savez_compressed(
            folder / (name + ".npz"),
            **shared,
            x=x,
            r=z,
            y=y,
            t=ids[name].OncotreeLineage.to_numpy(str),
            family=ids[name].PatientID.to_numpy(str),
        )
    registry.to_csv(folder / "cohort.tsv", sep="\t", index=False)
    for panel, rec in registry.groupby("panel"):
        obs = external(prior, panel, rec.label.to_list(), pilot)
        response = external(prior, panel, rec.loc[rec.cal, "label"].to_list(), targets)
        np.savez_compressed(
            folder / (panel + ".npz"),
            **shared,
            x=obs.astype("f4"),
            r=rr.loc[rec.model].to_numpy("f4"),
            y=response.astype("f4"),
            t=rec.tissue.to_numpy(str),
            family=rec.family.to_numpy(str),
            cal=rec.cal.to_numpy(bool),
        )
    receipt = dict(
        source_rows={k: len(v) for k, v in source.items()},
        eligible=registry.groupby("panel").size().to_dict(),
        excluded_receiving_families=len(excluded),
        targets=len(targets),
        previous_target_overlap=len(set(targets) & blocked),
        partner_targets=int(links.any(axis=0).sum()),
        edges=int(links.sum()),
        pilot=len(pilot),
    )
    (folder / "roster.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("volume", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    prepare(args.volume, args.folder)

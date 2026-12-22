"""Choose untouched assay targets and build higher-budget same-protein transfer inputs."""

import argparse
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from repeat_protein_data import external, gene_map, sources, token


def atlases(old, meta):
    c = (
        pd.read_csv(old / "ccle.csv.gz")
        .dropna(subset=["Uniprot_Acc"])
        .drop_duplicates("Uniprot_Acc", keep=False)
        .set_index("Uniprot_Acc")
    )
    cc = [k for k in c if re.fullmatch(r".+_TenPx\d+", k)]
    c = c[cc].T
    c.index = [k.rsplit("_", 1)[0] for k in c.index]
    c = c[~c.index.duplicated(keep=False)]
    p = pd.read_csv(old / "procan8498.tsv", sep="\t").set_index("Project_Identifier")
    p.columns = [s.split(";")[0] for s in p.columns]
    p = p.loc[:, ~p.columns.duplicated(keep=False)]
    m = pd.read_csv(old / "procan-metadata.tsv", sep="\t").set_index(
        "Project_Identifier"
    )
    p.index = m.loc[p.index, "SIDM"]
    p = p[~p.index.duplicated(keep=False)]
    out = {}
    for name, tab, k in (("CCLE", c, "CCLEName"), ("ProCan", p, "SangerModelID")):
        registry = meta.dropna(subset=[k]).drop_duplicates(k, keep=False)
        valid = registry[registry[k].isin(tab.index)]
        out[name] = tab.loc[valid[k]].set_axis(valid.index)
    return out


def prepare(volume, folder):
    old, prior, dep = sources(volume)
    base = folder.parent
    meta = pd.read_csv(old / "Model.csv").set_index("ModelID")
    meta = meta[(meta.ModelType == "Cell Line") & meta.EngineeredModel.isna()].dropna(
        subset=["PatientID", "OncotreeLineage"]
    )
    a = atlases(old, meta)
    reg = pd.read_csv(base / "cohort.tsv", sep="\t")
    # Use the old exclusions for ambiguous aliases as well as scored donors.
    from repeat_protein_data import get_roster

    transcript = dep / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    available = set(pd.read_csv(transcript, usecols=[0]).iloc[:, 0])
    _, excluded, assays = get_roster(old, prior, meta, available)
    rheader = pd.read_csv(transcript, nrows=0).columns
    symbols = [v.split(" (")[0] for v in rheader]
    unique = set(pd.Index(symbols)[~pd.Index(symbols).duplicated(keep=False)])
    mapping = gene_map(prior, unique)
    blocked = (
        set(np.load(prior / "tmt/inputs.npz")["target"])
        | set(np.load(prior / "rppa/inputs.npz")["target"])
        | set(np.load(base / "ProCan.npz")["targets"])
    )
    candidates = (assays["NCI60"] & assays["Shi"] & set(mapping)) - blocked
    pilots = np.load(base / "ProCan.npz")["pilot"].tolist()
    candidates -= set(pilots)
    coverage = {}
    for name, x in a.items():
        valid = meta.index.intersection(x.index)
        valid = valid[~meta.loc[valid].PatientID.isin(excluded)]
        coverage[name] = x.loc[valid].notna().mean()
    target = sorted(
        [t for t in candidates if max(coverage[k].get(t, 0.0) for k in a) >= 0.5],
        key=token,
    )[:1536]
    print(
        "Atlas eligibility", len(target), {k: len(v) for k, v in a.items()}, flush=True
    )
    if len(target) < 10:
        raise ValueError("Insufficient independent accession panel")
    allgenes = pilots + target
    g = [mapping[n] for n in allgenes]
    want = set(g)
    rna = pd.read_csv(
        transcript,
        usecols=[v for v, s in zip(rheader, symbols) if s in want or v == rheader[0]],
        index_col=0,
    )
    rna.columns = [c.split(" (")[0] for c in rna.columns]
    rna = rna[g]
    mat_ids = set().union(*(set(x.index) for x in a.values()))
    m = meta.loc[
        meta.index.isin(rna.index)
        & meta.index.isin(mat_ids)
        & ~meta.PatientID.isin(excluded)
    ]
    m = m.sort_index().drop_duplicates("PatientID")
    rec = reg[reg.model.isin(mat_ids)].copy()
    count = {}
    for panel, view in rec.groupby("panel"):
        rec.loc[view.index, "cal"] = False
        rec.loc[view.index[: min(12, len(view) // 2)], "cal"] = True
        count[panel] = [
            int(rec.loc[view.index, "cal"].sum()),
            int((~rec.loc[view.index, "cal"]).sum()),
        ]
    rec.to_csv(folder / "cohort.tsv", sep="\t", index=False)

    def inputs(ids):
        out = dict(
            target=np.array(target),
            pilot=np.array(pilots),
            rna=rna.loc[ids].to_numpy("f4"),
            families=meta.loc[ids].PatientID.to_numpy(str),
            models=np.asarray(ids, dtype=str),
            tissue=meta.loc[ids].OncotreeLineage.to_numpy(str),
        )
        for name, table in a.items():
            out[name] = table.reindex(index=ids, columns=allgenes).to_numpy("f4")
        return out

    np.savez_compressed(folder / "source.npz", **inputs(m.index))
    for panel, view in rec.groupby("panel"):
        c = view.cal.to_numpy(bool)
        labels = view.label.to_list()
        xp = external(prior, panel, labels, pilots)
        yy = external(prior, panel, view.loc[view.cal, "label"].to_list(), target)
        np.savez_compressed(
            folder / (panel + ".npz"),
            **inputs(view.model.to_list()),
            cal=c,
            x=xp.astype("f4"),
            calibration=yy.astype("f4"),
        )
    info = dict(
        targets=len(target),
        excluded_overlap=len(set(target) & blocked),
        source_donors=len(m),
        matched_sources=int(
            (m.index.isin(a["CCLE"].index) & m.index.isin(a["ProCan"].index)).sum()
        ),
        receiving=count,
    )
    (folder / "roster.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("volume", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    prepare(args.volume, args.folder)

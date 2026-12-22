"""Project independent RNA measurements onto protein genes without reading protein targets."""

import argparse
import gzip
import io
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def annotations(path):
    genes = pd.read_csv(
        path,
        sep="\t",
        dtype=str,
        usecols=[
            "symbol",
            "status",
            "prev_symbol",
            "alias_symbol",
            "ensembl_gene_id",
            "entrez_id",
        ],
    ).fillna("")
    genes = genes[genes.status == "Approved"]
    candidates = defaultdict(set)
    for row in genes.itertuples(index=False):
        for entry in (
            *row.alias_symbol.split("|"),
            *row.prev_symbol.split("|"),
            row.ensembl_gene_id,
            row.entrez_id,
        ):
            if entry:
                candidates[entry.upper()].add(row.symbol.upper())
    approved = {r: r for r in genes.symbol.str.upper()}
    return {
        **{k: next(iter(v)) for k, v in candidates.items() if len(v) == 1},
        **approved,
    }


def transcript_effect(table, mapping):
    z = table.assign(
        gene=table.gene_name.map(lambda g: mapping.get(str(g).upper())),
        level=pd.to_numeric(table.baseMean, errors="coerce"),
        logfc=pd.to_numeric(table.log2FoldChange, errors="coerce"),
    )
    z = z[z.gene.notna() & np.isfinite(z.level) & (z.level > 0) & np.isfinite(z.logfc)]
    z = z.sort_values(["gene", "level", "geneIDs"], ascending=[True, False, True])
    v = z.drop_duplicates("gene").set_index("gene")[["logfc"]]
    v["support"] = z.groupby("gene").size()
    return v


def donor_contrast(counts, meta):
    if len(set(meta["sample"])) != len(meta) or set(meta["sample"]) != set(counts):
        raise ValueError("Ambiguous RNA library assignments")
    columns = counts.sum()
    if (columns <= 0).any():
        raise ValueError("Empty RNA library")
    cpm = counts.div(columns, axis=1) * 1e6
    changes = {}
    for donor, group in meta.groupby("donor"):
        arms = [group.loc[group.hour == hour, "sample"].tolist() for hour in (0, 4)]
        if all(arms):
            # Technical libraries within a donor/time are averaged before contrasts.
            control, active = (cpm[cols].mean(1) for cols in arms)
            changes[donor] = np.log2((active + 0.5) / (control + 0.5)).where(
                (active + control) > 0
            )
    if not changes:
        raise ValueError("No paired 0- and 4-hour RNA donors")
    t = pd.DataFrame(changes)
    return pd.DataFrame(
        {"logfc": t.median(axis=1), "support": t.count(axis=1)}
    ).dropna()


def nagoya(root, mapping):
    primary = root / "PMC13485352.supp.zip"
    with (
        zipfile.ZipFile(primary) as outer,
        zipfile.ZipFile(
            io.BytesIO(outer.read("gkag797_supplemental_files.zip"))
        ) as inner,
    ):
        raw = inner.read("Table_S9.xlsx")
    book = load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
    rows = book["Table S9"].values
    table = pd.DataFrame(rows, columns=next(rows))
    book.close()
    return transcript_effect(table, mapping), {
        "source": "Nagoya original Supplementary Table S9, two independent RNA libraries per genotype",
        "selected_workbook": "Table_S9.xlsx",
        "rna_accession": "GSE308359",
        "raw_rows": len(table),
        "file": primary.name,
    }


def swiss(root, mapping):
    path = root / "GSE140244_rnaseq_gene_counts.txt.gz"
    mp = root / "GSE140244_rnaseq_meta_data.txt.gz"
    meta = pd.read_csv(mp, sep="\t", dtype={"Donor_ID": str}).rename(
        columns={
            "ExpressionMatrix_SampleID": "sample",
            "Donor_ID": "donor",
            "Time_point": "hour",
        }
    )
    meta = meta[meta.hour.isin((0, 4))]
    good = meta.groupby("donor").hour.nunique()
    meta = meta[meta.donor.isin(good[good == 2].index)]
    tab = pd.read_csv(
        path, sep="\t", usecols=["GENE_ID", *meta["sample"].tolist()]
    ).set_index("GENE_ID")
    # Normalize with the full reported library, then aggregate identifiable ENSG rows.
    lib = tab.sum()
    renamed = tab.rename(index=lambda k: mapping.get(k))
    grouped = renamed[renamed.index.notna()].groupby(level=0).sum()
    # Keep unmatched genes in each library denominator. They never enter the gene joins.
    grouped.loc["__UNMAPPED_RNA_DENOMINATOR__"] = lib - grouped.sum()
    ans = donor_contrast(grouped, meta).drop(
        "__UNMAPPED_RNA_DENOMINATOR__", errors="ignore"
    )
    return ans, {
        "source": "GSE140244 public gene counts from independently collected memory CD4 T cells",
        "donors": int(meta.donor.nunique()),
        "libraries": len(meta),
        "hours": [0, 4],
        "physical_input": "anti-CD3/CD28 beads; proteomics used plate-bound antibodies",
        "file": path.name,
        "metadata_file": mp.name,
    }


def zurich(root, mapping):
    path = root / "GSE55504_final_QN_4rep_file.sorted.txt.gz"
    cols = [f"rpkm_{arm}_Rep{i}" for arm in ("T2N", "T1DS") for i in range(4)]
    z = pd.read_csv(path, sep="\t", usecols=["type", "gene_name", *cols])
    z = z[z["type"] == "protein_coding"].copy()
    z["g"] = z.gene_name.map(lambda g: mapping.get(str(g).upper()))
    z = z[z.g.notna()]
    amb = set(z.loc[z.g.duplicated(keep=False), "g"])
    z = z[~z.g.isin(amb)].set_index("g")
    differences = []
    for i in range(4):
        wt, ds = (z[f"rpkm_{arm}_Rep{i}"] for arm in ("T2N", "T1DS"))
        differences.append(np.log2((ds + 0.5) / (wt + 0.5)).where((wt + ds) > 0))
    values = pd.concat(differences, axis=1)
    out = pd.DataFrame({"logfc": values.median(1), "support": values.count(1)}).dropna()
    return out, {
        "file": path.name,
        "source": "GSE55504 fetal fibroblast T2N/T1DS raw RPKM, four preparations each from one twin pair",
        "ambiguous_loci_excluded": len(amb),
        "times": "genotype-specific reference RNA drawn from the same donor cell lines in an independent study",
    }


def dundee(root, mapping):
    path = root / "GSE17941_family.soft.gz"
    with gzip.open(path, "rt") as stream:
        series = stream.read()
    plat = series.split("!platform_table_begin\n", 1)[1].split(
        "!platform_table_end", 1
    )[0]
    defs = (
        pd.read_csv(io.StringIO(plat), sep="\t", dtype=str)
        .set_index("ID")["Gene_ID"]
        .to_dict()
    )
    assays = {}
    sites = {}
    for s in series.split("^SAMPLE = ")[1:]:
        gsm = s.splitlines()[0]
        title = re.search(r"!Sample_title = (.*)", s)[1]
        m = re.fullmatch(
            r"MCF-10A, Er-src, (TAM|EtOH), 36 hour, biological rep (\d+)", title
        )
        if not m:
            continue
        part = s.split("!sample_table_begin\n")[1].split("!sample_table_end")[0]
        t = pd.read_csv(io.StringIO(part), sep="\t").set_index("ID_REF").VALUE
        t = t.rename(index=lambda v: mapping.get(defs.get(v, "")))
        t = t[t.index.notna()]
        t = t[~t.index.duplicated(keep=False)]
        assays[gsm] = t
        sites[gsm] = m[1]
    if sites != {"GSM448818": "TAM", "GSM448819": "TAM", "GSM448825": "EtOH"}:
        raise ValueError("The 36-hour RNA reference/treated libraries differ from GEO")
    values = pd.DataFrame(assays)
    treated = values[[g for g, v in sites.items() if v == "TAM"]].median(1)
    control = values["GSM448825"]
    out = pd.DataFrame(
        {"logfc": treated - control, "support": values.notna().sum(1)}
    ).dropna()
    return out, {
        "file": path.name,
        "source": "GSE17941 GPL9188 Entrez probeset RMA/ComBat log2 signals",
        "samples": sites,
        "RNA_exposure_hour": 36,
        "protein_pulse_start_exposure_hour": 48,
        "early_forecast_exposure_hours": [51, 54],
        "protein_target_exposure_hour": 72,
        "species": "human",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    opt = cli.parse_args()
    root = opt.root
    mapping = annotations(root / "HGNC_complete.tsv")
    stats = {}
    for site, reader in [
        ("nagoya", nagoya),
        ("swiss", swiss),
        ("zurich", zurich),
        ("dundee", dundee),
    ]:
        table, rec = reader(root, mapping)
        table = table.sort_index()
        if (
            not len(table)
            or table.index.has_duplicates
            or not np.isfinite(table.logfc).all()
        ):
            raise ValueError("Missing or ambiguous source RNA")
        dest = root / (site + "_rna.npz")
        save_npz(
            dest,
            {
                "gene": np.array(table.index, dtype=str),
                "logfc": table.logfc.to_numpy(),
                "support": table.support.to_numpy(int),
            },
        )
        rec.update(
            genes=len(table),
            rna_sha256=digest(dest),
            source_sha256=digest(root / rec["file"]),
            gene_reference_sha256=digest(root / "HGNC_complete.tsv"),
        )
        if "metadata_file" in rec:
            rec["metadata_sha256"] = digest(root / rec["metadata_file"])
        stats[site] = rec
        print(site, len(table), flush=True)
    save_json(root / "rna_registry.json", stats)

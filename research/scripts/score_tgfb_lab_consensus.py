"""Compare frozen sustained TGFβ birth laws against MGH arrays and Florida RNA-seq."""
import argparse
import csv
import gzip
import math
import sqlite3
import tarfile
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean, median

from freeze_tgfb_lab_consensus import OUT
from score_flat90_transfer import RESULTS, REG, read_json, require, save, sha
from score_tgfb_cross_lab import geo_design

SEAL = "2f314f06f7769163c367872c0a88fed8aaa6c161fea5800e8e5c284057d86cd6"
SOURCES = RESULTS / "tgfb_lab_consensus_sources.json"


def unique_genes(rows, enrolled):
    # Group against all genes first. An off-panel hit still makes a transcript ambiguous.
    by_identifier, multiple = defaultdict(set), set()
    for identifier, gene, flagged in rows:
        if gene:
            by_identifier[identifier].add(gene)
        if flagged:
            multiple.add(identifier)
    return {identifier:enrolled[next(iter(owners))] for identifier,owners in by_identifier.items()
            if identifier not in multiple and len(owners)==1 and next(iter(owners)) in enrolled}


def query_package(directory, name, version, query):
    member = f"{name}/inst/extdata/{name.removesuffix('.db')}.sqlite"
    with tarfile.open(directory/f"{name}_{version}.tar.gz") as package, closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(package.extractfile(member).read())
        return db.execute(query).fetchall()


def florida_folds(control, treated):
    require(len(control)==len(treated)==3 and all(math.isfinite(v) and v>=0 for v in (*control,*treated)),
            "Need three nonnegative TPM values per treatment")
    def contrast(a,b):
        return math.log2((mean(b)+.1)/(mean(a)+.1))
    return contrast(control,treated), [contrast(control[:i]+control[i+1:],treated[:j]+treated[j+1:])
                                      for i in range(3) for j in range(3)]


def florida(directory, ids):
    name = "TxDb.Hsapiens.UCSC.hg19.knownGene"
    rows = query_package(directory,name,"3.2.2","SELECT t.tx_name, g.gene_id, 0 FROM transcript t LEFT JOIN gene g USING (_tx_id)")
    targets = unique_genes(rows,ids)
    reference = {r[0] for r in rows}
    design = geo_design(directory/"GSE134298_series_matrix.txt.gz")
    titles = dict(zip(design["!Sample_geo_accession"][0],design["!Sample_title"][0],strict=True))
    arms = {}
    libraries, transcript_counts = [], None
    for gsm in [3941616,3941617,3941618,3941625,3941626,3941627]:
        replicate = (gsm-3941616)%3+1
        is_control = gsm<3941625
        tag = "D6" if is_control else "TGFbD6"
        accession = "GSM"+str(gsm)
        expected_title = f"10A{tag}_{replicate}" + (f"_S{replicate+9}" if is_control else "")
        require(titles[accession] == expected_title, "Changed six-day sample identity")
        path=directory/f"{accession}_MCF10A{tag}_{replicate}.tsv.gz"
        amounts, seen = {}, set()
        with gzip.open(path,"rt") as stream:
            for row in csv.DictReader(stream,delimiter="\t"):
                transcript=row["target_id"]
                require(transcript not in seen,"Repeated Kallisto target")
                seen.add(transcript)
                if transcript in targets:
                    entry = amounts.setdefault(targets[transcript], [0.,0.,0])
                    count, tpm = float(row["est_counts"]),float(row["tpm"])
                    require(all(math.isfinite(v) and v>=0 for v in (count,tpm)), "Invalid estimate")
                    entry[0] += count
                    entry[1] += tpm
                    entry[2] += 1
        require(seen == reference and len(seen)==82960,"Sequencing transcript index differs from the reference")
        counts = {g:a[2] for g,a in amounts.items()}
        require(transcript_counts is None or counts == transcript_counts, "Target coverage changed")
        transcript_counts = counts
        libraries.append(amounts)
        arms[accession] = titles[accession]
    contrasts, all_estimates = {}, {}
    for g in sorted(transcript_counts):
        counts = [v[g][0] for v in libraries]
        tpm = [v[g][1] for v in libraries]
        all_estimates[g] = dict(counts=counts, tpm=tpm, transcripts=transcript_counts[g])
        if min(counts) >= 10:
            observed, omissions = florida_folds(tpm[:3],tpm[3:])
            contrasts[g] = dict(observed=observed, omit=omissions)
    return contrasts, dict(libraries=arms, estimates=all_estimates, exact_index_matches=len(reference))


def mgh(directory, ids, accessions):
    rows = query_package(directory,"hugene20sttranscriptcluster.db","8.8.0","SELECT probe_id,gene_id,is_multiple FROM probes")
    targets = unique_genes(rows,ids)
    supported = {}
    with gzip.open(directory/"GPL16686-platform.soft.gz","rt") as stream:
        for line in stream:
            if line.startswith("!platform_table_begin"):
                break
        for row in csv.DictReader(stream,delimiter="\t"):
            probe = row["ID"]
            if probe == "!platform_table_end":
                break
            if probe in targets:
                require(probe not in supported,"Repeated platform probe")
                owners = accessions.get(row["GB_ACC"].split(".")[0],set())
                if not owners or owners=={targets[probe]}:
                    supported[probe] = targets[probe]
    samples = [f"GSM42639{i}" for i in range(34,40)]
    path = directory/"GSE143625_series_matrix.txt.gz"
    design = geo_design(path)
    require(design["!Sample_geo_accession"][0]==samples and design["!Sample_title"][0]==[
        "1_Untreated Total mRNA","2_Day 3 TGF-b Total mRNA","3_Day 6 TGF-b Total mRNA",
        "4_Untreated Polysome","5_Day 3 TGF-b Polysome","6_Day 6 TGF-b Polysome"], "Changed MGH study design")
    per_gene = defaultdict(dict)
    with gzip.open(path,"rt") as stream:
        for line in stream:
            if line.startswith("!series_matrix_table_begin"):
                break
        for row in csv.DictReader(stream,delimiter="\t"):
            probe = row["ID_REF"]
            if probe in supported:
                g = supported[probe]
                require(probe not in per_gene[g],"Repeated expression probe")
                values = [float(row[s]) for s in samples]
                require(all(map(math.isfinite,values)), "Invalid RMA value")
                per_gene[g][probe] = values
    require(sum(map(len,per_gene.values()))==len(supported),"An enrolled probe is absent from the expression table")
    contrasts = {str(day):{g:dict(observed=median(v[index]-v[0] for v in probes.values()),probes=len(probes))
                           for g,probes in per_gene.items()} for day,index in [(3,1),(6,2)]}
    myc_fractions = {}
    for day,index in [(3,1),(6,2)]:
        total = contrasts[str(day)]["MYC"]["observed"]
        bound = median(v[3+index]-v[3] for v in per_gene["MYC"].values())
        myc_fractions[str(day)] = dict(total_log2=total,polysome_log2=bound,polysome_over_total_fold=2**(bound-total))
    return contrasts, dict(probes=per_gene, array_order=samples, MYC_fractions=myc_fractions)


def scored(records, forecast, groups):
    by_gene = {}
    for g,row in records.items():
        if g not in forecast:
            continue
        obs = row["observed"]
        pred = forecast[g]
        gain = {k:abs(obs)-abs(obs-v) for k,v in pred.items()}
        by_gene[g] = dict(**row, prediction=pred, gain=gain)
    summaries = {}
    for name,panel in groups.items():
        selected = sorted(set(panel)&by_gene.keys())
        if selected:
            summaries[name] = dict(n=len(selected),mae={k:mean(abs(by_gene[g]["observed"]-by_gene[g]["prediction"][k])
                for g in selected) for k in next(iter(forecast.values()))})
    return dict(records=by_gene, panels=summaries)


def score(directory):
    require(sha(OUT)==SEAL,"Changed registered release")
    registry = read_json(REG)["genes"]
    ids_expected = {g:r["id"] for g,r in registry.items() if r["id"]}
    ids_expected["MYC"]="ENSG00000136997"
    ids,accessions = {},defaultdict(set)
    receipts = read_json(SOURCES)
    for name,r in receipts.items():
        require(sha(directory/name)==r["sha256"],"Unexpected source: "+name)
    with gzip.open(directory/"Boston-audit-HGNC-complete-set.txt.gz","rt") as stream:
        for row in csv.DictReader(stream,delimiter="\t"):
            g=row["symbol"]
            if row["status"]=="Approved" and g in ids_expected:
                require(row["ensembl_gene_id"]==ids_expected[g] and row["entrez_id"] not in ids,
                        "Conflicting frozen gene identity")
                ids[row["entrez_id"]]=g
                for attr in ("refseq_accession","ena"):
                    for acc in filter(None,row.get(attr,"").split("|")):
                        accessions[acc.split(".")[0]].add(g)
    frozen=read_json(OUT)
    require(set(frozen["days"]["3"])|{"MYC"} <= set(ids.values()),"Unmapped enrolled gene")
    groups={"all":frozen["days"]["3"],"remainder":frozen["remainder"],"historical":frozen["historical"]}
    fl,fl_info=florida(directory,ids)
    array,array_info=mgh(directory,ids,accessions)
    scores={"Florida":{"6":scored(fl,frozen["days"]["6"],groups)}, "MGH":{}}
    for day,records in array.items():
        scores["MGH"][day]=scored(records,frozen["days"][day],groups)
        scores["MGH"][day]["one_probe"]=scored({g:v for g,v in records.items() if v["probes"]==1},frozen["days"][day],groups)["panels"]
    return dict(studies=scores, Florida=fl_info, MGH=array_info, source_manifest_sha256=sha(SOURCES), forecast_sha256=SEAL,
                MYC_Florida=dict(observed=fl["MYC"],predictions=frozen["MYC"]["6"]),code_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    save(RESULTS/"tgfb_lab_consensus_independent.json.gz",score(parser.parse_args().directory))

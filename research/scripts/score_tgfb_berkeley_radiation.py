"""Score the sealed irradiated RNA cultures, and the within-experiment factorial interaction."""
import argparse
import csv
import gzip
from collections import defaultdict
from itertools import product
from pathlib import Path
import re
from statistics import mean,median

import numpy as np

from freeze_tgfb_berkeley_radiation import FROZEN,NAMES,PLAN
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_tgfb_berkeley_eight_day import HASHES,MATRIX,PLATFORM,probe_table,summarize
from score_tgfb_cross_lab import geo_design

SEAL="a02c5f6fe859efc99706f98e2e8503ef9a88e8d90e67a1cb413f8c99d019d94e"
FAMILY="GSE8240_family.soft.gz"
GROUPS=({"ir":["IR2Gyd8_11","IR2Gyd8_12"],"combined":["IRTGFBd8_11","IRTGFBd8_13"]},
        {"ir":["IR2Gyd8_21","IR2Gyd8_22"],"combined":["IRTGFBd8_21","IRTGFBd8_23"],
         "sham":["sham_21","sham_22","sham_23"],"tgfb":["TGFBd8_22","TGFBd8_23"]})


def gene_effects(probes,contrasts,unique=False):
    # Combining contrasts at the probeset preserves pairing for the four-arm interaction.
    estimates={}
    for gene,records in probes.items():
        values=[]
        for probe,signal in records.items():
            if unique and not re.fullmatch(r"\d+_at",probe):
                continue
            effect=0.
            for weight,control,treated in contrasts:
                effect+=weight*(mean(signal[s] for s in treated)-mean(signal[s] for s in control))
            values.append(effect)
        if values:
            estimates[gene]=median(values)
    return estimates


def mapping(hgnc,freeze):
    with gzip.open(hgnc,"rt") as f:
        current={r["symbol"]:r for r in csv.DictReader(f,delimiter="\t") if r["status"]=="Approved"}
    aliases=defaultdict(set)
    for gene,r in current.items():
        for alias in (*r["alias_symbol"].split("|"),*r["prev_symbol"].split("|")):
            if alias:
                aliases[alias].add(gene)
    hallmark={}
    for symbol in freeze["hallmark"]:
        if symbol in current:
            hallmark[symbol]=symbol
        elif len(aliases[symbol])==1:
            hallmark[symbol]=next(iter(aliases[symbol]))
    targets=set(freeze["ids"])
    require(all(current[g]["ensembl_gene_id"]==ens for g,ens in freeze["ids"].items()),"Target identity changed")
    roster={g for g in targets|set(hallmark.values()) if current[g]["entrez_id"]}
    entrez={current[g]["entrez_id"]:g for g in roster}
    require(len(entrez)==len(roster),"Entrez maps to multiple approved symbols")
    return set(hallmark.values()),entrez,hallmark


def read_arrays(directory,hgnc,freeze):
    paths={**HASHES,FAMILY:"9f26e9ed4ccf1cd43bbd315158023c911870901e4d2d20343df630fdf78ade8f"}
    for name,digest in paths.items():
        require(sha(hgnc if name==hgnc.name else directory/name)==digest,"Changed physical file "+name)
    design=geo_design(directory/MATRIX)
    titles=dict(zip(design["!Sample_geo_accession"][0],design["!Sample_title"][0],strict=True))
    require(titles==NAMES and freeze["samples"]==NAMES,"Sample registration changed")
    matrix={}
    for row in probe_table(directory/MATRIX):
        probe=row["ID_REF"]
        require(probe not in matrix,"Duplicate series probeset")
        matrix[probe]=tuple(float(row[s]) for s in NAMES)
    require(len(matrix)==22277,"Unexpected series probe coverage")
    # Every deposited measurement is checked against a second serialization.
    positions={s:i for i,s in enumerate(NAMES)}
    seen={}
    with gzip.open(directory/FAMILY,"rt") as f:
        for line in f:
            if line.startswith("^SAMPLE = "):
                accession=line.rstrip().split(" = ",1)[1]
                require(accession in NAMES and accession not in seen,"Unexpected family sample")
                seen[accession]=set()
            elif line.rstrip()=="!sample_table_begin":
                require(f.readline().rstrip()=="ID_REF\tVALUE","Unsupported family table")
                for line in f:
                    if line.startswith("!sample_table_end"):
                        break
                    probe,value=line.rstrip().split("\t")
                    require(probe not in seen[accession] and matrix[probe][positions[accession]]==float(value),"Family/series expression mismatch")
                    seen[accession].add(probe)
    require(seen.keys()==NAMES.keys() and all(probes==matrix.keys() for probes in seen.values()),"Incomplete independent source read")
    hallmark,entrez,hallmark_map=mapping(hgnc,freeze)
    grouped=defaultdict(dict)
    for row in probe_table(directory/PLATFORM):
        probe=row["ID"]
        gene=entrez.get(row["Gene ID"].strip())
        if gene and probe in matrix and not probe.endswith("_x_at") and not probe.startswith("AFFX"):
            vals=matrix[probe]
            if np.isfinite(vals).all():
                require(probe not in grouped[gene] and 0<min(vals)<=max(vals)<25,"Invalid eligible RMA probe")
                grouped[gene][probe]=dict(zip(NAMES.values(),vals,strict=True))
    return grouped,hallmark,dict(digests=paths,n_probes=len(matrix),n_arrays=len(seen),mapped_hallmark=hallmark_map)


def contrast(group,weight=1):
    return weight,group["ir"],group["combined"]


def omitted(group,remove):
    return {name:[sample for sample in members if sample not in remove] for name,members in group.items()}


def score(directory,hgnc):
    require(sha(FROZEN)==SEAL,"Changed held forecasts")
    forecast=read_json(FROZEN)
    grouped,hallmark,audit=read_arrays(directory,hgnc,forecast)
    predictions=forecast["predictions"]
    panel_genes={"broad":list(predictions),"remainder":forecast["remainder"],"changed":forecast["changed"]}
    def analyze(contrasts,unique=False,interaction=False):
        values=gene_effects(grouped,contrasts,unique)
        hm=sorted(hallmark & values.keys())
        scores={}
        for label,registered in panel_genes.items():
            genes=[g for g in registered if g in values]
            if interaction:
                scores[label]=dict(n=len(genes),mean_absolute=mean(abs(values[g]) for g in genes),
                                   median_signed=median(values[g] for g in genes),
                                   positive=sum(values[g]>.05 for g in genes),negative=sum(values[g]<-.05 for g in genes))
            else:
                scores[label]=summarize(values,predictions,genes)
        return dict(panels=scores,hallmark=dict(n=len(hm),median_log2=median(values[g] for g in hm),
                                                positive=sum(values[g]>0 for g in hm)),values=values)
    def compact(point):
        return dict(hallmark=point["hallmark"],panels={k:v.get("mae",v) for k,v in point["panels"].items()})
    groups=GROUPS
    primary=[contrast(group,.5) for group in groups]
    direct={str(i):analyze([contrast(v)]) for i,v in enumerate(groups,1)}
    pairs={s:analyze([(1,["IR2Gyd8_"+s],["IRTGFBd8_"+s])]) for s in ("11","21")}
    second=groups[1]
    def difference(group):
        return [contrast(group),(-1,group["sham"],group["tgfb"])]
    interaction=analyze(difference(second),interaction=True)
    direct_omissions={}
    for ir,combined in product(sum((v["ir"] for v in groups),[]),sum((v["combined"] for v in groups),[])):
        direct_omissions[ir+"/"+combined]=compact(analyze([contrast(omitted(v,(ir,combined)),.5) for v in groups]))
    interaction_omissions={}
    for excluded in product(*(second[g] for g in ("sham","tgfb","ir","combined"))):
        interaction_omissions["/".join(excluded)]=compact(analyze(difference(omitted(second,excluded)),interaction=True))
    unirradiated=analyze([(1,second["sham"],second["tgfb"])])
    prior=read_json(RESULTS/"tgfb_berkeley_eight_day_transfer.json.gz")["experiment_two"]["values"]
    require(set(prior)==set(predictions).intersection(unirradiated["values"])
            and max(abs(x-unirradiated["values"][g]) for g,x in prior.items())<1e-12,"Earlier sham arm failed replay")
    return dict(primary=analyze(primary),strict_probes=analyze(primary,unique=True),experiment=direct,paired_suffix=pairs,
                direct_omissions=direct_omissions,experiment_two_unirradiated=unirradiated,
                experiment_two_interaction=interaction,strict_interaction=analyze(difference(second),unique=True,interaction=True),
                interaction_omissions=interaction_omissions,sources=audit,forecast_sha256=SEAL,
                code_sha256=sha(Path(__file__)),plan_sha256=sha(PLAN))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("hgnc",type=Path)
    args=parser.parse_args()
    save(RESULTS/"tgfb_berkeley_radiation_transfer.json.gz",score(args.directory,args.hgnc))

"""Test sealed native RNA responses against matched-day parental MCF10A cultures."""
import argparse
from collections import Counter
import csv
import gzip
import json
from math import isfinite, log2
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import spearmanr

from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_smad_rna import normalize_counts

FORECAST = RESULTS / "tgfb_six_day_native_forecasts.json.gz"
MANIFEST = RESULTS / "tgfb_contemporaneous_sources.json"
PREDICTIONS = ("native_full", "native_weighted")


def vehicle_agreement(entrez, author, ncbi):
    ranks = {}
    for parity in (0, 1):
        chosen = np.asarray(entrez) % 2 == parity
        n = int(chosen.sum())
        correlation = float(spearmanr(np.asarray(author)[chosen], np.asarray(ncbi)[chosen]).statistic) if n >= 2 else None
        ranks[str(parity)] = dict(genes=n, spearman=correlation if correlation is not None and isfinite(correlation) else None)
    values = [v["spearman"] for v in ranks.values() if v["genes"] >= 500 and v["spearman"] is not None]
    label = None
    if len(values) == 2:
        if min(values) >= .5:
            label = "Vehicle1"
        elif max(values) <= -.5:
            label = "Vehicle2"
    return dict(day2_vehicle=label, parity_halves=ranks)


def marginal(arm, positive):
    a, b = arm
    return dict(vehicle=a, treated=b, fold=mean(b)/mean(a) if mean(a)>0 else None,
                numbered_folds=[v/u if u>0 else None for u,v in zip(a,b,strict=True)],
                omit_one_per_arm_folds=[mean([v for j,v in enumerate(b) if j!=k]) /
                                        mean([v for j,v in enumerate(a) if j!=i])
                                        if any(v>0 for j,v in enumerate(a) if i!=j) else None
                                        for i in range(len(a)) for k in range(len(b))],
                usable=mean(a)>=positive and mean(b)>=positive)


def fraction_contrast(total, polysomal):
    whole, bound = marginal(total,1), marginal(polysomal,1)
    def relative(a,b):
        return a/b if a is not None and b is not None and b>0 else None
    return dict(total=whole, polysomal=bound, polysomal_over_total=relative(bound["fold"],whole["fold"]),
                number_matched_ratio_of_ratios=[relative(a,b) for a,b in zip(bound["numbered_folds"],whole["numbered_folds"])],
                omit_one_per_arm_ratio_of_ratios=[relative(a,b) for a,b in zip(bound["omit_one_per_arm_folds"],whole["omit_one_per_arm_folds"])])


def read_table(path):
    with gzip.open(path,"rt") as stream:
        source=csv.DictReader(stream,delimiter="\t")
        return list(source)


def score_panel(observations, native, historical, clock):
    ix=native["minutes"].index(clock)
    scored={}
    for gene,logs in observations.items():
        y=mean(logs)
        estimates={"constant":0., **{model:native["models"][model][gene][ix] for model in PREDICTIONS}}
        scored[gene]=dict(culture_log2=logs, observed_log2=y, prediction=estimates,
                          error={name:abs(pred-y) for name,pred in estimates.items()})
    groups={}
    for label,genes in (("panel",set(scored)-{"MYC"}),("historical",set(scored)&set(historical)),("MYC",{"MYC"}&set(scored))):
        if genes:
            groups[label]=dict(genes=sorted(genes),mae={m:mean(scored[g]["error"][m] for g in genes) for m in ["constant",*PREDICTIONS]},
                               gain_005={m:sorted(g for g in genes if scored[g]["error"]["constant"]-scored[g]["error"][m]>.05)
                                         for m in PREDICTIONS})
    return dict(genes=scored,groups=groups)


def polysome_study(directory, genes):
    path=directory/"GSE81955_10_quant_gene_reads_normalized.txt.gz"
    rows=read_table(path)
    with gzip.open(path,"rt") as f:
        labels=Counter(next(csv.reader(f,delimiter="\t")))
    with (directory/"GSE81955_series_matrix.metadata.txt").open() as f:
        design=[r for r in csv.reader(f,delimiter="\t") if r]
    def metadata(key):
        return next(r[1:] for r in design if r[0]==key)
    treatment=next(r[1:] for r in design if r[0]=="!Sample_characteristics_ch1" and r[1].startswith("treatment:"))
    authority={name:(gsm,cell,frac,arm) for name,gsm,cell,frac,arm in zip(
        metadata("!Sample_title"),metadata("!Sample_geo_accession"),metadata("!Sample_source_name_ch1"),metadata("!Sample_description"),treatment,strict=True)}
    indexed={r["Sample name"]:r for r in rows}
    expected={f"10{f}{i}{t}" for f in "TE" for t in "MP" for i in (1,2,3)}
    require(set(indexed)==expected and len(rows)==12,"Unexpected library set")
    specimens={}
    for name,row in indexed.items():
        gsm,cell,organ,condition=authority[name]
        frac="total" if name[2]=="T" else "polysomal"
        arm="minus" if name[-1]=="M" else "plus"
        require(cell=="MCF10A cells" and row["cell type"]=="MCF10A" and row["RNA_source"]==frac+"_mRNA" and
                organ==frac+" mRNA" and row["TGFb"]==arm and "72h" in condition and
                (("vehicle" in condition) if arm=="minus" else ("5 ng/mL" in condition)),"Sample source mapping differs")
        specimens[name]=gsm
    collected={}
    for g in sorted(genes):
        if labels[g]!=1:
            continue
        amounts={f:[[float(indexed[f"10{f}{i}{arm}"][g]) for i in (1,2,3)] for arm in "MP"] for f in "TE"}
        require(all(v>=0 and isfinite(v) for series in amounts.values() for group in series for v in group),"Invalid normalized signal")
        collected[g]=fraction_contrast(amounts["T"],amounts["E"])
    primary={g:[log2(r["total"]["fold"])] for g,r in collected.items() if r["total"]["usable"]}
    return primary,dict(specimens=specimens, all_fraction_signals=collected,missing_or_ambiguous=sorted(genes-set(collected)))


def library_ratios(counts):
    normalized,_=normalize_counts(counts,"CPM")
    return np.log2((normalized[:,0]+.5)/(normalized[:,1]+.5))


def two_day_study(directory, genes):
    rep1=read_table(directory/"GSE145850_Rep1_log2FPKM.txt.gz")
    rep2=read_table(directory/"GSE145850_Rep2_FPKM.txt.gz")
    source=read_table(directory/"GSE145850_raw_counts_GRCh38.p13_NCBI.tsv.gz")
    cols=("GSM4337708","GSM4337710","GSM4337724","GSM4337725")
    ids={r["GeneID"]:i for i,r in enumerate(source)}
    require(len(ids)==len(source),"Duplicate NCBI gene ID")
    count=np.array([[int(r[c]) for c in cols] for r in source])
    author_control=np.array([[float(r[f"Vehicle{i} Read count"]) for i in (1,2)] for r in rep2])
    public_control=np.array([[int(r[g]) for g in ("GSM4337724","GSM4337723")] for r in source])
    author_diff,public_diff=map(library_ratios,(author_control,public_control))
    n_ids=Counter(r["Gene_ID"] for r in rep2)
    matched=[(i,ids[r["Gene_ID"]],int(r["Gene_ID"])) for i,r in enumerate(rep2)
             if r["Gene_ID"].isdigit() and r["Gene_ID"] in ids and n_ids[r["Gene_ID"]]==1 and r["Gene_Symbol"] not in genes
             and min(author_control[i])>=10 and min(public_control[ids[r["Gene_ID"]]])>=10]
    assignment=vehicle_agreement([t for _,_,t in matched],[author_diff[i] for i,_,_ in matched],
                                 [public_diff[j] for _,j,_ in matched])
    idx1=Counter(r["GeneName"] for r in rep1)
    idx2=Counter(r["Gene_Symbol"] for r in rep2)
    observed={}
    adjusted={}
    diagnostics={}
    count_scores={}
    for row in rep1:
        g=row["GeneName"]
        if g not in genes or row["IsConfounded"]!="FALSE" or idx1[g]!=1:
            continue
        a,b=[float(row[k]) for k in ("2010 MCF10A D2","2d + T")]
        if min(a,b)<1 or not all(map(isfinite,(a,b))):
            continue
        observed[g]=[b-a]
        adjusted[g]=[log2((2**b-1)/(2**a-1))]
        diagnostics[g]=dict(rep1_day2_log_signal=[a,b])
    for row in rep2:
        g=row["Gene_Symbol"]
        if g not in genes or idx2[g]!=1:
            continue
        rkeys={k.strip():k for k in row}
        amounts=[float(row[rkeys[k+" FPKM"]]) for k in ("Vehicle1","Vehicle2","2d +T")]
        diagnostics.setdefault(g,{})["rep2_vehicle1_vehicle2_treated_FPKM"]=amounts
        if g in observed and assignment["day2_vehicle"]:
            v=amounts[int(assignment["day2_vehicle"][-1])-1]
            if min(v,amounts[2])>=1:
                fold=log2(amounts[2]/v)
                observed[g].append(fold)
                adjusted[g].append(fold)
        if row["Gene_ID"] in ids:
            idx=ids[row["Gene_ID"]]
            if min(count[idx])>=10:
                count_scores[g]=idx
    if assignment["day2_vehicle"]:
        primary={g:v for g,v in observed.items() if len(v)==2}
        plusone={g:adjusted[g] for g in primary}
    else:
        primary,plusone=observed,adjusted
    ncbi={}
    for method in ("CPM","median_ratio"):
        norm,factors=normalize_counts(count,method)
        ncbi[method]=dict(factors=factors.tolist(), log2={g:[log2((norm[i,k+1]+.5)/(norm[i,k]+.5)) for k in (0,2)]
                                                          for g,i in count_scores.items()})
    alt={}
    for k in (0,1):
        alt["Vehicle"+str(k+1)]={g:[v[0],log2(a[2]/a[k])] for g,v in observed.items()
                if (a:=diagnostics[g].get("rep2_vehicle1_vehicle2_treated_FPKM")) and min(a[2],a[k])>=1}
    return primary,dict(vehicle=assignment,first_run_confounded_rows=sum(r["IsConfounded"]=="TRUE" for r in rep1),
                        sample_accessions=cols,author_signals=diagnostics,log_plus_one=plusone,candidate_vehicles=alt,ncbi=ncbi)


def evaluate(upstream):
    require(sha(FORECAST)=="926e0055d3b9a9fbd1fd63c5ecacbecee98f638b89a9ed00e1bc5b29e108c18a","Changed native profiles")
    for filename,entry in json.loads(MANIFEST.read_bytes()).items():
        path=upstream/filename
        require(path.stat().st_size==entry["bytes"] and sha(path)==entry["sha256"],f"Changed source {path}")
    native=read_json(FORECAST)
    genes=set(native["models"]["native_full"])
    historical=read_json(RESULTS/"tgfb_sustained_rna_forecasts.json.gz")["historical"]
    directory=upstream/"tgfb_contemporaneous_rna"
    three,three_details=polysome_study(directory,genes)
    two,two_details=two_day_study(directory,genes)
    base={name:score_panel(data,native,historical,clock) for name,data,clock in
          (("GSE145850_day2",two,2880),("GSE81955_day3",three,4320))}
    contrasts={}
    alternatives=dict(author_log_plus_one=two_details["log_plus_one"],**two_details["candidate_vehicles"],
                      **{k:v["log2"] for k,v in two_details["ncbi"].items()})
    for k,rows in alternatives.items():
        contrasts[k]=score_panel(rows,native,historical,2880)
    common=set(two)&set(three)-{"MYC"}
    both={}
    for model in PREDICTIONS:
        groups=[s["groups"]["panel"]["gain_005"][model] for s in base.values()]
        both[model]=sorted(common.intersection(*groups))
    return dict(primary=base,sensitivity_day2=contrasts,day2=two_details,day3=three_details,
                common_panel=sorted(common),gain_in_both=both,native_forecast_sha256=sha(FORECAST),
                source_manifest_sha256=sha(MANIFEST),plan_sha256=sha(RESULTS.parent/"docs/TGFB_CONTEMPORANEOUS_RNA_PLAN.md"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("upstream",type=Path)
    a=cli.parse_args()
    save(RESULTS/"tgfb_contemporaneous_native_scored.json.gz",evaluate(a.upstream))

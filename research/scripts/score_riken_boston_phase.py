"""Test frozen untreated RIKEN phase profiles against the separate Boston single-cell assay."""
import argparse
import csv
import gzip
from pathlib import Path
from statistics import mean

import numpy as np
from scipy import sparse

from freeze_riken_boston_phase import DAYS,FROZEN,PLAN,marker_calls,phase_sums
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_tgfb_cross_lab import geo_design
from score_tgfb_six_day_single_cell import pairwise_log

SEAL="5797af4c9a94c2ff5c1ee0b506f40f9acde42291d1b5b51bd811e1d4f1be6951"


def mixture_shift(profile,control,treated):
    q=np.asarray(profile)
    a,b=np.asarray(control),np.asarray(treated)
    require(q.shape==a.shape==b.shape==(3,) and min(q)>0 and min(a)>0 and min(b)>0,"Missing phase quantities")
    return float(np.log2(np.dot(q,b/b.sum())/np.dot(q,a/a.sum())))


def matrices(directory,known,excluded):
    design=directory/"GSE200981_series_matrix.txt.gz"
    source=directory/"GSE200981_scRNAseq_processed.tsv.gz"
    require(sha(design)==known["design_sha256"] and sha(source)==known["source_sha256"],"Changed original Boston files")
    meta=geo_design(design)
    tags=known["samples"]
    labels={a:b for a,b in zip(meta["!Sample_geo_accession"][0],meta["!Sample_description"][0],strict=True)}
    require(all(labels[p["gsm"]]==p["tag"] for p in tags.values()),"Boston sample assignments changed")
    with gzip.open(source,"rt") as f:
        reader=csv.reader(f,delimiter="\t")
        header=next(reader)
        columns=[[i for i,s in enumerate(header) if s.endswith("_"+tags[str(day)]["tag"])] for day in DAYS]
        require([len(v) for v in columns]==[tags[str(day)]["cells"] for day in DAYS],"Incomplete recipient cells")
        use=[i for group in columns for i in group]
        rows,symbols=[],[]
        for row in reader:
            if row[0].startswith(("ERCC-","__")):
                continue
            symbols.append(row[0])
            rows.append(np.fromiter((int(row[i]) for i in use),np.int32,count=len(use)))
    counts=sparse.csr_matrix(np.array(rows)); del rows
    require(counts.min()>=0 and counts.shape==(known["matrix_rows"],len(use)),"Invalid Boston UMI matrix")
    calls,markers=marker_calls(counts,symbols,excluded)
    cohort=np.repeat(DAYS,[len(v) for v in columns])
    baseline=[s not in excluded for s in symbols]
    pooled={}
    for day in DAYS:
        pooled[day]=phase_sums(counts[:,cohort==day],calls[cohort==day],baseline)
        require(pooled[day][2].sum()==tags[str(day)]["total_UMI"],"Boston RNA totals failed independent replay")
    return symbols,pooled,markers


def errors(records,genes):
    require(genes,"Empty common panel")
    gains={g:{model:abs(records[g]["observed"])-abs(pred-records[g]["observed"])
              for model,pred in records[g]["predicted"].items()} for g in genes}
    names=records[genes[0]]["predicted"]
    return dict(genes=genes,n=len(genes),MAE={model:mean(abs(records[g]["observed"]-records[g]["predicted"][model]) for g in genes)
                                              for model in names},gains=gains)


def score(directory,frozen):
    require(sha(frozen)==SEAL,"Changed frozen phase concentrations")
    fit=read_json(frozen)
    archived_path=RESULTS/"tgfb_six_day_single_cell_transfer.json.gz"
    archived=read_json(archived_path)
    exclude=set(fit["excluded"])
    labels,pooled,markers=matrices(directory,archived,exclude)
    rows={g:labels.index(sym) for g,sym in archived["physical_symbols"].items() if g in fit["donors"]}
    require(all(labels.count(labels[i])==1 and labels[i] in fit["aliases"][g] for g,i in rows.items()),"Ambiguous target")
    counts={g:[int(pooled[day][0][i].sum()) for day in DAYS] for g,i in rows.items()}
    require(all(values==archived["target_UMI"][g] for g,values in counts.items()),"Original Boston target UMIs differ")
    observed_schemes=("target_excluded_mass","all_mass","median_ratio")
    records={method:{} for method in observed_schemes}
    for j,day in enumerate(DAYS[1:],1):
        known=archived["outcomes"][str(day)]
        for method in observed_schemes:
            day_records={}
            # For the median-ratio observation, use the independently frozen non-target denominator for predictions.
            denominator=2 if method=="all_mass" else 1
            q="per_all_UMI" if method=="all_mass" else "per_background_UMI"
            control,treated=pooled[0][denominator],pooled[day][denominator]
            for g,raw in counts.items():
                if min(raw[0],raw[j])<10:
                    continue
                if method=="median_ratio":
                    y=known["median_ratio"]["records"][g]["paired_log2"][0]
                else:
                    y=float(pairwise_log(np.array([raw[0],raw[j]]),np.array([control.sum(),treated.sum()])))
                    if method=="all_mass":
                        require(abs(y-known["whole_library"]["records"][g]["paired_log2"][0])<1e-12,"Boston fold differs")
                donor=fit["donors"][g]
                shift=mixture_shift(donor[q],control,treated) if donor["eligible"] else 0.
                models=fit["forecast"][str(day)][g]
                day_records[g]=dict(observed=y,predicted={"constant":0.,"composition":shift,**models,
                    **{name+"_plus_composition":pred+shift for name,pred in models.items()}},donor_supported=donor["eligible"])
            records[method][day]=day_records
    analyses={}
    for method,clocks in records.items():
        methods={}
        for name,group in (("all",set(fit["donors"])),("remainder",set(fit["remainder"]))):
            common=sorted(group.intersection(*(p.keys() for p in clocks.values()))&
                          {g for g,v in fit["donors"].items() if v["eligible"]})
            for common_only in (False,True):
                by_day={day:errors(point,common if common_only else sorted(group&point.keys())) for day,point in clocks.items()}
                names=next(iter(by_day.values()))["MAE"]
                averages={m:mean(v["MAE"][m] for v in by_day.values()) for m in names}
                same={g:{m:mean(v["gains"][g][m] for v in by_day.values()) for m in names} for g in common}
                methods[name+("_common_supported" if common_only else "_measurable")]=dict(
                    counts={d:r["n"] for d,r in by_day.items()},equal_day_MAE=averages,
                    day_MAE={d:r["MAE"] for d,r in by_day.items()},common_wins_gt_005={
                        m:[g for g,v in same.items() if v[m]>.05] for m in names})
        analyses[method]=methods
    weights={d:dict(background_UMI=v[1].tolist(),all_UMI=v[2].tolist(),cells=v[3].tolist()) for d,v in pooled.items()}
    return dict(analyses=analyses,weights=weights,boston_markers=markers,records=records,donor_sha256=SEAL,
                original_Boston_sha256=sha(archived_path),source_sha256=archived["source_sha256"],
                plan_sha256=sha(PLAN),script_sha256=sha(Path(__file__)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--forecast",type=Path,default=FROZEN)
    parser.add_argument("--output",type=Path,default=RESULTS/"rna_riken_boston_phase_transfer.json.gz")
    args=parser.parse_args()
    save(args.output,score(args.source,args.forecast))
    print(sha(args.output))

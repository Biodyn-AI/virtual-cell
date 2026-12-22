"""Freeze early-culture adjustments, then evaluate RNA re-entry on two independent experiments."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path
import re
import warnings

import numpy as np

from phase_clock_transfer import write_json
from reentry_expression import GRID, FAN_HOURS, SENTINELS, calibrate_prefix, digest, interpolate, methods, read_json


def geo_table(path):
    with gzip.open(path,"rt",errors="replace") as f:
        for line in f:
            if "table_begin" in line:
                break
        for row in csv.DictReader(f,delimiter="\t"):
            if row["ID"].startswith("!"):
                break
            yield row


def mapping(raw, study):
    if study=="Chang":
        return {r["ID"]:r["Gene symbol"] for r in geo_table(raw/"GPL2670.annot.gz")
                if r["Gene symbol"] and not re.search(r"[/|; ]",r["Gene symbol"])}
    accessions=defaultdict(set)
    with gzip.open(raw/"hgnc.tsv","rt") as f:
        for r in csv.DictReader(f,delimiter="\t"):
            if r["status"]=="Approved":
                for a in r["refseq_accession"].split("|"):
                    if a.strip():
                        accessions[a.strip().split(".")[0]].add(r["symbol"])
    result={}
    for r in geo_table(raw/"waters-platform.gz"):
        matches=accessions.get(r["GB_ACC"].split(".")[0],set())
        if len(matches)==1:
            result[r["ID"]]=next(iter(matches))
    return result


def clocks(titles, study):
    hours=[]
    for title in titles:
        if study=="Waters":
            m=re.fullmatch(r"(untreated control|(\d+)hr treatment), rep[123]",title)
            if not m:
                raise ValueError(title)
            hours.append(float(m[2] or 0))
        else:
            m=re.fullmatch(r"Serum response of fibroblasts (\d+)( 1/2)? (hr|min)\.(?: \([BC]\))?",title)
            if not m:
                raise ValueError(title)
            t=float(m[1])+(.5 if m[2] else 0.)
            hours.append(t/60 if m[3]=="min" else t)
    return np.array(hours)


def observed(raw, study, cutoff, allowed):
    p=raw/("waters-matrix.gz" if study=="Waters" else "chang-matrix.gz")
    annot=mapping(raw,study)
    by_gene=defaultdict(list)
    with gzip.open(p,"rt") as f:
        rows=csv.reader(f,delimiter="\t")
        for row in rows:
            if not row:
                continue
            if row[0]=="!Sample_title":
                t=clocks(row[1:],study)
            if row[0]=="!series_matrix_table_begin":
                break
        header=next(rows)
        if len(header)-1!=len(t):
            raise ValueError("GEO column count differs from sample design")
        eligible=np.flatnonzero(t<=cutoff)
        ix=np.array([i+1 for i in eligible])
        hours=np.unique(t[eligible])
        for row in rows:
            if not row or row[0].startswith("!"):
                break
            g=annot.get(row[0])
            if g not in allowed:
                continue
            # Read only the enrolled prefix in calibration mode.
            vals=np.array([float(row[i]) if row[i].strip().lower() not in ("","null","na","nan") else np.nan for i in ix])
            averages=np.array([np.mean(vals[t[eligible]==h]) for h in hours])
            by_gene[g].append(averages - averages[0])
    # A missing probe-time does not invalidate a different observed probe for that gene.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        by_gene={g:np.nanmedian(v,axis=0) for g,v in by_gene.items()}
    return hours, by_gene


def freeze(raw, weights, study):
    model=read_json(weights)
    h,early=observed(raw,study,8.,set(model["genes"]))
    genes=[g for g in model["genes"] if g in early and np.isfinite(early[g]).all()]
    positions={g:i for i,g in enumerate(model["genes"])}
    y=np.array([early[g] for g in genes])
    curves=methods(model,[positions[g] for g in genes])
    # Save only registered decision clocks. Both single-culture assays end at 24 h.
    late=np.array([13.,18.,24.] if study=="Waters" else [10.,12.,16.,20.,24.])
    inputs={"constant":np.zeros((len(genes),len(late))),"persistence":np.repeat(y[:,-1:],len(late),axis=1)}
    reg=h[-3:]
    xp=reg-reg.mean()
    slope=(y[:,-3:]@xp)/(xp@xp)
    inputs["recent_trend"]=y[:,-1:]+slope[:,None]*(late-h[-1])
    for base in ("donor","entry","native_entry","linear_entry"):
        for tag, adjusted in calibrate_prefix(GRID,curves[base],h,y).items():
            inputs[base+"_"+tag]=interpolate(GRID,adjusted,late)
    return {"study":study,"genes":genes,"early_hours":h.tolist(),"late_hours":late.tolist(),
            "model_sha256":digest(weights),"forecasts":{k:v.round(6).tolist() for k,v in inputs.items()}}


def summarize(pred, truth, genes, groups, hours):
    summary={}
    for group,members in groups.items():
        keep=[j for j,g in enumerate(genes) if g in members]
        if not keep:
            continue
        y=truth[keep]
        scores={}
        for key,values in pred.items():
            p=values[keep]
            a=np.abs(y-p)
            scores[key]={"mae":float(a.mean()),"rmse":float(np.sqrt(((p-y)**2).mean())),
                         "mae_at_hour":dict(zip(hours.astype(str),a.mean(axis=0).tolist())),
                         "genes_beating_constant":int((a.mean(axis=1)+1.e-9<abs(y).mean(axis=1)).sum())}
        summary[group]={"n":len(keep),"scores":scores}
    return summary


def score(raw, weights, lock, expected):
    if digest(lock)!=expected:
        raise ValueError("Unknown early forecast seal")
    model,early=read_json(weights),read_json(lock)
    if digest(weights)!=early["model_sha256"]:
        raise ValueError("Donor fit changed")
    study=early["study"]
    hours,measurements=observed(raw,study,24.,set(model["genes"]))
    donor_pos={g:i for i,g in enumerate(model["genes"])}
    genes=[g for g in model["genes"] if g in measurements and np.isfinite(measurements[g]).all()]
    if len(genes)<50:
        raise ValueError("Too few mapped receiving genes")
    group={"cycle":set(SENTINELS),"native":set(model["native_rna_log2"]),"all":set(genes)}
    truth=np.array([measurements[g] for g in genes])
    curves=methods(model,[donor_pos[g] for g in genes])
    pred={k:interpolate(GRID,v,hours) for k,v in curves.items()}
    report={}
    for name,mask in (("full",hours>0),("late",hours>8)):
        report[name]=summarize({k:v[:,mask] for k,v in pred.items()},truth[:,mask],genes,group,hours[mask])
        native_genes=[g for g in genes if g in group["native"]]
        native_model=np.array([np.interp(hours[mask],FAN_HOURS,model["native_rna_log2"][g]) for g in native_genes])
        if native_genes:
            y=np.array([measurements[g][mask] for g in native_genes])
            ref=summarize({"native_cell":native_model},y,native_genes,{"native":set(native_genes)},hours[mask])
            report[name]["native"]["scores"].update(ref["native"]["scores"])
    positions={g:i for i,g in enumerate(early["genes"])}
    idx=[positions[g] for g in genes]
    late=np.array(early["late_hours"])
    if not np.array_equal(hours[hours>8],late):
        raise ValueError("Unexpected held time course")
    cond={k:np.asarray(v)[idx] for k,v in early["forecasts"].items()}
    cond.update({k:v[:,hours>8] for k,v in pred.items()})
    report["with_early_RNA"]=summarize(cond,truth[:,hours>8],genes,group,late)
    return {"study":study,"genes":genes,"scores":report,"early_sha256":expected,"model_sha256":digest(weights),
            "assay_sha256":digest(raw/("waters-matrix.gz" if study=="Waters" else "chang-matrix.gz"))}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["freeze","score"])
    p.add_argument("raw",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--study",choices=["Waters","Chang"])
    p.add_argument("--lock",type=Path)
    p.add_argument("--expected")
    a=p.parse_args()
    out=freeze(a.raw,a.weights,a.study) if a.mode=="freeze" else score(a.raw,a.weights,a.lock,a.expected)
    write_json(a.output,out)
    print(digest(a.output))

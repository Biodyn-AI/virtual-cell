"""Compare frozen intervention ranks and expression changes against independent biological replicates."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

from competitive_arc_reference import digest
from competitive_arc_reference_external import effects, evaluate
from competitive_arc_reference_pds import compare_ranks
from competitive_arc_reference_quantitative import compare_errors
from competitive_crispri import dump


def read_profiles(path,genes,targets):
    axis={g:i for i,g in enumerate(genes)}
    values=np.full((len(targets),len(genes)),np.nan)
    seen=set();ambiguous=set()
    with gzip.open(path,"rt") as stream:
        for row in csv.DictReader(stream,delimiter="\t"):
            j=axis.get(row["gene"])
            if j is None:continue
            if j in seen:ambiguous.add(j);continue
            seen.add(j)
            control=float(row["CTRL"])
            for i,t in enumerate(targets):
                values[i,j]=float(row[t])-control if row[t]!="NA" else np.nan
    if ambiguous:values[:,sorted(ambiguous)]=np.nan
    return values


def score(raw,forecast,quantitative,out,tail=None):
    targets,genes,banks,primary=effects(forecast)
    with np.load(quantitative) as q:
        if q["genes"].tolist()!=genes or q["external_targets"].tolist()!=targets:
            raise ValueError("Incompatible independently frozen quantitative axes")
        for key in ("selected","liu","training_median","training_mean","zero"):
            banks["quantitative_"+key]=q["external_"+key]
    if tail is not None:
        with np.load(tail) as q:
            if q["genes"].tolist()!=genes or q["external_targets"].tolist()!=targets:
                raise ValueError("Incompatible centered retrieval axes")
            primary="centered_tail"
            banks[primary]=q["external"]
    states={}
    for state in ("primed","naive"):
        with (raw/(state+"_counts.tsv")).open() as f:
            counts=list(csv.DictReader(f,delimiter="\t"))
        for sample in sorted({r["sample"] for r in counts}):
            name=state+"_"+sample
            observed=read_profiles(raw/(name+".tsv.gz"),genes,targets)
            n={r["target"]:int(r["n"]) for r in counts if r["sample"]==sample}
            present=[i for i,t in enumerate(targets) if n.get(t,0)>0]
            tested=[targets[i] for i in present];y=observed[present]
            bank={k:x[present] for k,x in banks.items()}
            s=evaluate(y,tested,genes,bank)
            common=np.isfinite(y).all(axis=0)
            for key,x in bank.items():
                # Magnitude errors use all shared genes, a common single-cell log-expression observable.
                e=np.abs(y[:,common]-x[:,common]).mean(axis=1)
                s["scores"][key].update(mae=float(e.mean()),errors=dict(zip(tested,e)))
            s["paired_ranks"]={k:compare_ranks(s["scores"][primary]["per_target"],v["per_target"])
                               for k,v in s["scores"].items() if k!=primary}
            s["paired_errors"]={k:compare_errors(s["scores"]["quantitative_selected"]["errors"],v["errors"])
                                for k,v in s["scores"].items() if k!="quantitative_selected"}
            s["counts"]=n;s["file_cells"]=int(counts[0]["total_cells"]);s["median_depth"]=float(counts[0]["median_total"])
            states[name]=s
    report=dict(states=states,primary=primary,ranking_bank_sha256=digest(forecast),quantitative_bank_sha256=digest(quantitative))
    if tail is not None:report["tail_bank_sha256"]=digest(tail)
    dump(out,report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("raw","forecast","quantitative","out"):p.add_argument(k,type=Path)
    p.add_argument("--tail",type=Path)
    a=p.parse_args();score(**vars(a))

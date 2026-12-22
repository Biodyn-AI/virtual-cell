"""Fetch and score the two 16-hour comparisons on the sealed common RNA panel."""
import argparse
import csv
import gzip
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from smad_transfer_v2 import PRIMARY, load, normalized_counts, save, sha

STUDY = "https://ftp.ncbi.nlm.nih.gov/geo/"
UPPSALA = [
    f"GSM{gsm}_UB-2871-MI-{label}_S{sample}_L002_Filtered_paired_aligned.txt.gz"
    for gsm,label,sample in zip(range(9059030,9059036),["CTRL-1","CTRL-2","CTRL-3","TGF-1","TGF-2","TGF-3"],
                               [102,103,131,129,101,130])]
JEONG = "GSE190031_tpm-values-all-samples.txt.gz"


def fetch(directory):
    directory.mkdir(parents=True,exist_ok=True)
    files={n:STUDY+"samples/GSM9059nnn/"+n.split("_")[0]+"/suppl/"+n for n in UPPSALA}
    files[JEONG]=STUDY+"series/GSE190nnn/GSE190031/suppl/"+JEONG
    for name,url in files.items():
        dst=directory/name
        if dst.exists(): continue
        with urlopen(url, timeout=45) as source:
            raw=source.read()
        if not gzip.decompress(raw): raise ValueError("Empty public file")
        staged=dst.with_suffix(".partial")
        staged.write_bytes(raw)
        staged.replace(dst)


def rows_for_ids(ids, axis):
    unique={}
    for idx,label in enumerate(axis):
        stable=label.split(".")[0]
        unique[stable]=idx if stable not in unique else None
    return {g:unique[g] for g in ids if unique.get(g) is not None}


def counts(directory):
    axis=None
    columns=[]
    for name in UPPSALA:
        with gzip.open(directory/name,"rt") as f:
            rows=csv.reader((s for s in f if not s.startswith("#")),delimiter="\t")
            head=next(rows)
            if head[0]!="Geneid" or len(head)!=7: raise ValueError("Unexpected featureCounts schema")
            values=[(row[0],int(row[-1])) for row in rows]
        genes=[g for g,_ in values]
        if axis is not None and genes!=axis: raise ValueError("Different featureCounts axes")
        axis=genes
        columns.append([v for _,v in values])
    matrix=np.asarray(columns,dtype=float).T
    if np.any(matrix<0): raise ValueError("Negative read counts")
    return axis,matrix


def tpm(directory):
    with gzip.open(directory/JEONG,"rt") as f:
        rows=csv.DictReader(f,delimiter="\t")
        names=[f"{arm}{rep}" for arm in ("C","T") for rep in range(1,4)]
        values=[(row["gene"],[float(row[n]) for n in names]) for row in rows]
    values_by_gene=np.array([val for _,val in values])
    if not np.isfinite(values_by_gene).all() or np.any(values_by_gene<0):
        raise ValueError("Invalid TPM values")
    return [g for g,_ in values],values_by_gene


def describe(expression, pseudo, predictions, genes):
    observed=np.log2((expression[:,3:].mean(1)+pseudo)/(expression[:,:3].mean(1)+pseudo))
    errors={m:np.abs(observed-p) for m,p in predictions.items()}
    n=len(observed)
    ix=np.random.default_rng(190031).integers(n,size=(10000,n))
    report={}
    for method,p in predictions.items():
        err=errors[method]
        gain=err-errors[PRIMARY]
        row=dict(mae=float(err.mean()),paired_gain_of_primary=float(gain.mean()),
                 gain_95=np.quantile(np.mean(gain[ix],axis=1),[.025,.975]).tolist(),
                 direction=float(np.mean(np.sign(p)==np.sign(observed))))
        if np.std(p)>0 and np.std(observed)>0: row["correlation"]=float(np.corrcoef(p,observed)[0,1])
        report[method]=row
    # The authors number the biological repeats. This measurement-based reference has receiving data.
    repeat=np.log2((expression[:,3:]+pseudo)/(expression[:,:3]+pseudo))
    loo={m:[] for m in [*predictions,"other_two_repeats"]}
    for rep in range(3):
        remain=np.arange(3)!=rep
        reference=np.log2((expression[:,3:][:,remain].mean(1)+pseudo)/(expression[:,:3][:,remain].mean(1)+pseudo))
        for m,p in {**predictions,"other_two_repeats":reference}.items():
            loo[m].append(float(np.abs(repeat[:,rep]-p).mean()))
    return dict(genes=genes,observed=observed.tolist(),six_sample_abundances=expression.tolist(),
                methods=report, numbered_replicate_mae=loo)


def score(folder, bank, study):
    if study=="Uppsala":
        axis,raw=counts(folder)
        primary=normalized_counts(raw,"median"); alt=normalized_counts(raw,"total")
        good=np.all(raw[:,:3]>=10,axis=1);second=good; pseudo=alt_pseudo=.5
        dose="100.0";files=UPPSALA
    else:
        axis,raw=tpm(folder)
        primary=alt=raw
        good=np.all(raw[:,:3]>=1,axis=1)
        second=good & np.all(raw>0,axis=1)
        pseudo=.1; alt_pseudo=0.;dose="400.0";files=[JEONG]
    mapping=rows_for_ids(bank["ids"],axis)
    def select(matrix,criteria,pc):
        ids=[i for i,g in enumerate(bank["ids"]) if g in mapping and criteria[mapping[g]]]
        rows=[mapping[bank["ids"][i]] for i in ids]
        forecasts={m:np.array(v)[ids] for m,v in bank["predictions"][dose].items()}
        return describe(matrix[rows],pc,forecasts,[bank["genes"][i] for i in ids])
    return dict(primary=select(primary,good,pseudo),sensitivity=select(alt,second,alt_pseudo),
                source_sha256={n:sha(folder/n) for n in files}, unfiltered_features=len(axis))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("forecast","directory","output"):parser.add_argument(key,type=Path)
    parser.add_argument("forecast_sha")
    args=parser.parse_args()
    if sha(args.forecast)!=args.forecast_sha:raise ValueError("Sealed forecast differs")
    bank=load(args.forecast)
    if bank["minutes"]!=960:raise ValueError("This score is for the predeclared 16-hour clock")
    fetch(args.directory)
    save(args.output,dict(forecast_sha256=args.forecast_sha,scorer_sha256=sha(__file__),
                          studies={s:score(args.directory,bank,s) for s in ("Uppsala","Jeong")}))

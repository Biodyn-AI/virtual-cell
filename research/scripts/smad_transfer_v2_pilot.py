"""Fit and freeze gene-disjoint transcriptome forecasts from one target-lab pilot pair."""
import argparse
import csv
import gzip
import io
from pathlib import Path
from xml.etree import ElementTree
import zipfile

import numpy as np

from forecast_tgfb_smad_rna import donor_indices
from score_tgfb_cross_lab import geo_design
from smad_transfer_v2 import RESULTS, ROOT, load, normalized_counts, sha
from smad_transfer_v2_score import JEONG, UPPSALA

NAMES=("Hartmann","Freiburg","Iowa","Boston")
PENALTIES=(.01,.1,1.,10.)
PRIMARY="pilot_huber"
SOURCES=("donor-rpkm.csv","GSE210499_count_MCF10A_RNA_seq_MCF10A_RNA_seq.txt.gz",
         "GSE74377_RNAseq_DESeq2.xlsx.gz","GSE74377_series_matrix.txt.gz",
         "GSE193985_series_matrix.txt.gz","Boston-audit-HGNC-complete-set.txt.gz")


def unique_pairs(pairs):
    values={}
    for key,value in pairs:
        if not key:continue
        values[key]=value if key not in values else None
    return {k:v for k,v in values.items() if v is not None}


def hartmann(path):
    measurements=[]
    with path.open() as f:
        rows=csv.reader(f);cols=donor_indices(next(rows))
        ix=np.array([[cols["high",t,rep] for rep in [1,2,3]] for t in (720,1440)])
        for row in rows:
            basal=np.array([[float(row[k]) for k in tp] for tp in ix[:,:,0]])
            if np.min(basal)<1:continue
            treated=np.array([[float(row[k]) for k in tp] for tp in ix[:,:,1]])
            curves=np.log2((treated+.1)/(basal+.1)).mean(axis=1)
            measurements.append((row[-1],float((2*curves[0]+curves[1])/3)))
    return unique_pairs(measurements)


def freiburg(path):
    design=load(RESULTS/"tgfb_smad_freiburg_rna.json.gz")["samples"]
    with gzip.open(path,"rt") as f:
        rows=csv.reader(f,delimiter="\t");head=next(rows)
        names=[];values=[]
        for fields in rows:
            names.append(fields[0]);values.append([float(v) for v in fields[1:]])
    matrix=np.array(values);normalized=np.log2(normalized_counts(matrix,"median")+.5)
    controls={design[n]["block"]:i for i,n in enumerate(head) if design[n]["minute"]==0}
    effects=[]
    for t in (720,1440):
        deltas=[normalized[:,i]-normalized[:,controls[design[n]["block"]]]
                for i,n in enumerate(head) if design[n]["minute"]==t]
        effects.append(np.mean(deltas,axis=0))
    good=matrix[:,list(controls.values())].min(axis=1)>=10
    return unique_pairs((name,(2*effects[0][i]+effects[1][i])/3) for i,name in enumerate(names) if good[i])


def iowa(path,design_path,symbols):
    design=geo_design(design_path)
    labels=dict(zip(design["!Sample_title"][0],design["!Sample_description"][-1]))
    with gzip.open(path,"rb") as f, zipfile.ZipFile(io.BytesIO(f.read())) as wb:
        strings=["".join(s.itertext()) for s in ElementTree.fromstring(wb.read("xl/sharedStrings.xml"))]
        rows=iter(ElementTree.fromstring(wb.read("xl/worksheets/sheet1.xml")).findall(".//{*}row"))
        header={strings[int(c.findtext("{*}v"))]:c.get("r")[:-1] for c in next(rows)}
        columns=[header[labels[f"MCF10A/Mock-{arm} rep{r}"]] for arm in ("NC","TGFβ1-24hr") for r in (1,2)]
        values=[]
        for row in rows:
            cells={c.get("r").rstrip("0123456789"):c for c in row};g=cells.get("A")
            if g is None or g.get("t")!="s": continue
            sym=strings[int(g.findtext("{*}v"))]
            if sym not in symbols or not all(k in cells for k in columns):continue
            v=np.array([float(cells[k].findtext("{*}v")) for k in columns])
            if np.isfinite(v).all():values.append((symbols[sym],float(v[2:].mean()-v[:2].mean())))
    return unique_pairs(values)


def boston(path,entrez):
    design=geo_design(path)
    gsm=dict(zip(design["!Sample_title"][0],design["!Sample_geo_accession"][0]))
    with gzip.open(path,"rt") as f:
        rows=csv.reader(f,delimiter="\t")
        for r in rows:
            if r==["!series_matrix_table_begin"]:break
        head=next(rows);cols=[head.index(gsm[s]) for s in ("Untreated_Control","TGF_4_hours","TGF_day_1")]
        values=[]
        for r in rows:
            if r==["!series_matrix_table_end"]:break
            g=entrez.get(r[0].removesuffix("_at"))
            if g:
                base,early,late=(float(r[k]) for k in cols)
                values.append((g,.4*early+.6*late-base))
    return unique_pairs(values)


def source_bank(folder):
    paths=[folder/n for n in SOURCES]
    with gzip.open(paths[-1],"rt") as f:
        h=[r for r in csv.DictReader(f,delimiter="\t") if r['status']=="Approved" and r['ensembl_gene_id']]
    approved=set(unique_pairs((r["ensembl_gene_id"],r["symbol"]) for r in h))
    symbols=unique_pairs((r["symbol"],r["ensembl_gene_id"]) for r in h)
    entrez=unique_pairs((r["entrez_id"],r["ensembl_gene_id"]) for r in h)
    banks=[hartmann(paths[0]),freiburg(paths[1]),iowa(paths[2],paths[3],symbols),boston(paths[4],entrez)]
    genes=sorted(approved.intersection(*banks))
    if len(genes)<1000:raise ValueError("Insufficient common source genes")
    return genes,np.array([[b[g] for b in banks] for g in genes])


def signed_multiplier(x,y):
    keep=np.abs(x)>1e-10
    if not np.any(keep):return 0.
    ratios=y[keep]/x[keep];weights=np.abs(x[keep]);order=np.argsort(ratios)
    index=np.searchsorted(np.cumsum(weights[order]),.5*weights.sum())
    return float(np.clip(ratios[order[index]],-2,2))


def coefficients(x,y,penalty,robust):
    prior=np.ones(x.shape[1])/x.shape[1]
    strength=penalty*np.sum(x*x)/x.shape[1]
    weights=np.ones(len(y));w=prior
    for _ in range(30 if robust else 1):
        gram=x.T@(weights[:,None]*x)+strength*np.eye(x.shape[1])
        rhs=x.T@(weights*y)+strength*prior
        candidate=np.linalg.lstsq(gram,rhs,rcond=None)[0]
        if np.max(np.abs(candidate-w))<1e-8:break
        w=candidate;error=np.abs(y-x@w)
        huber_scale=max(1e-6,1.345*1.4826*np.median(error))
        weights=np.minimum(1.,huber_scale/np.maximum(error,1e-12))
    return candidate


def train_penalty(x,pilot):
    selected={}
    for robust in (False,True):
        losses=[]
        for penalty in PENALTIES:
            errors=[]
            for source in range(x.shape[1]):
                rest=np.delete(x,source,axis=1);y=x[:,source]
                w=coefficients(rest[pilot],y[pilot],penalty,robust)
                errors.append(np.abs(rest[~pilot]@w-y[~pilot]).mean())
            losses.append(float(np.mean(errors)))
        selected[robust]=PENALTIES[int(np.argmin(losses))]
    return selected


def predictions(source,ids,y,penalties):
    x=source[ids];means=source.mean(1);medians=np.median(source,axis=1)
    profiles={**{name:source[:,i] for i,name in enumerate(NAMES)},"mean":means,"median":medians}
    output={"unchanged":np.zeros(len(source)),**profiles}
    candidates=list(profiles)
    losses=[]
    for name,profile in profiles.items():
        p=profile[ids]; output["scaled_"+name]=profile*signed_multiplier(p,y)
        loo=[]
        for i in range(len(y)):
            keep=np.arange(len(y))!=i
            loo.append(abs(p[i]*signed_multiplier(p[keep],y[keep])-y[i]))
        losses.append(np.mean(loo))
    best=candidates[int(np.argmin(losses))]
    output["selected_scalar"]=output["scaled_"+best]
    models={"least_squares":(0.,False),"pilot_ridge":(penalties[False],False),
            PRIMARY:(penalties[True],True)}
    weights={}
    for m,(pen,r) in models.items():
        w=coefficients(x,y,pen,r);output[m]=source@w;weights[m]=w
    return output,weights,best


def read_pilot(folder,study,rep,pilot):
    # Discard all non-panel rows before reading any receiving numeric field.
    if study=="Jeong":
        with gzip.open(folder/JEONG,"rt") as f:
            rows=csv.DictReader(f,delimiter="\t")
            values=unique_pairs((r["gene"].split(".")[0],(float(r[f"C{rep+1}"]),float(r[f"T{rep+1}"])))
                                for r in rows if r["gene"].split(".")[0] in pilot)
        return {g:np.log2((t+.1)/(c+.1)) for g,(c,t) in values.items() if c>=1}
    arms=[]
    for name in [UPPSALA[rep],UPPSALA[rep+3]]:
        with gzip.open(folder/name,"rt") as f:
            generator=(r for r in csv.reader(f,delimiter="\t") if r and r[0].split(".")[0] in pilot)
            arms.append(unique_pairs((r[0].split(".")[0],float(r[-1])) for r in generator))
    genes=sorted(set(arms[0])&set(arms[1]))
    counts=np.array([[arm[g] for arm in arms] for g in genes])
    normalized=normalized_counts(counts,"median")
    return {g:np.log2((normalized[i,1]+.5)/(normalized[i,0]+.5)) for i,g in enumerate(genes) if counts[i,0]>=10}


def freeze(donors,receivers,out):
    genes,x=source_bank(donors)
    all_pilot=set(load(RESULTS/"smad_transfer_v2_frozen.json.gz")["ids"])
    pilot=np.array([g in all_pilot for g in genes])
    penalties=train_penalty(x,pilot)
    bank=dict(genes=np.array(genes),historical_sources=np.array(NAMES),source_profiles=x,
              all_excluded_ids=np.array(sorted(all_pilot)),training_penalties=np.array([penalties[False],penalties[True]]),
              donor_sha256=np.array([sha(donors/n) for n in SOURCES]),plan_sha256=sha(ROOT/"docs/smad_transfer_v2_pilot_plan.md"))
    for study in ("Uppsala","Jeong"):
        for rep in range(3):
            measured=read_pilot(receivers,study,rep,all_pilot)
            idx=[i for i,g in enumerate(genes) if g in measured]
            if len(idx)<15:raise ValueError("Insufficient pilot overlap")
            y=np.array([measured[genes[i]] for i in idx])
            p,w,best=predictions(x,idx,y,penalties)
            prefix=study+str(rep)
            bank.update(methods=np.array(list(p)),**{prefix:np.stack(list(p.values())),prefix+"_pilot":np.array(idx),
                        prefix+"_measured":y,prefix+"_weights":np.stack(list(w.values())),prefix+"_selected":best})
    np.savez_compressed(out,**bank)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("donors","receivers","out"):p.add_argument(arg,type=Path)
    args=p.parse_args()
    freeze(args.donors,args.receivers,args.out)

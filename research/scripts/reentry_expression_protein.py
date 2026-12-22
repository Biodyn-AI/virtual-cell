"""Test whether first-order turnover links the re-entry RNA program to measured protein changes."""
import argparse
from collections import defaultdict
import csv
import io
from pathlib import Path
import sys
import tarfile

import numpy as np

from phase_clock_transfer import write_json
from reentry_expression import GRID, digest, interpolate, methods, read_json, relax
from score_reentry_expression import observed

HOURS=np.array([.25,1.,4.,8.,13.,18.,24.])
OMIT={"ACTN1","PTGS2"}


def protein_curve(rna, half):
    if not np.isfinite(half).all() or np.any(np.asarray(half)<=0):
        raise ValueError("A positive finite replacement time is required")
    return np.log2(relax(2.**rna.T,.25,half,1.).T)


def replacement(raw):
    # Block B exactly matches the separate transformed table. Take the
    # complementary basal fit (A) only when the previously used diagnostics pass.
    with tarfile.open(raw/"ly-basal.tgz") as z:
        stream=io.TextIOWrapper(z.extractfile(z.getmembers()[0]),encoding="utf-8-sig")
        rd=csv.reader(stream,delimiter="\t")
        names=next(rd)
        last=names.index("id",names.index("id")+1)
        vals=defaultdict(list)
        for row in rd:
            r=dict(zip(names[:last],row[:last]))
            try:
                half,tau,err,he,off=(float(r[k]) for k in ("half","tau","tau_err","half_err","offset"))
            except ValueError:
                continue
            if (0<tau<=72 and 0<err<12 and half>0 and he>0 and off>0
                    and np.isclose(half,tau*np.log(2.),rtol=2.e-5)):
                vals[r["Gene"]].append(half)
    return {g:v[0] for g,v in vals.items() if len(v)==1}


def workbook(raw):
    # Read an unmodified legacy workbook with the archived pure-Python reader.
    wheel,=raw.glob("xlrd-*.whl")
    sys.path.insert(0,str(wheel))
    import xlrd
    return xlrd.open_workbook(str(raw/"waters-s3"))


def rows(raw, assay, outcomes):
    book=workbook(raw)
    sh=book.sheet_by_name("FTICR 511 proteins" if assay=="FTICR" else "Powerblot 83 proteins")
    cols=sh.row_values(0)
    col=cols.index("GeneSymbol" if assay=="FTICR" else "Gene Symbol")
    start=cols.index("15min" if assay=="FTICR" else "15 min")
    assert [str(c).replace(" ","") for c in cols[start:]]==["15min","1hr","4hr","8hr","13hr","18hr","24hr"]
    for i in range(1,sh.nrows):
        g=str(sh.cell_value(i,col)).strip()
        if not g or g in OMIT or str(sh.cell_value(i,0))=="IPI00163147":
            continue
        if assay=="Powerblot":
            # Antibodies recording a modified phosphosite measure a different outcome.
            label=str(sh.cell_value(i,cols.index("Protein Name"))).lower()
            if "phospho" in label or "p-ser" in label or "p-tyr" in label or "p-thr" in label:
                continue
        vals=None
        if outcomes:
            vals=np.array([v if isinstance(v,(int,float)) else np.nan for v in sh.row_values(i,start)],float)
            vals *= np.log2(10.)  # Published supplement explicitly defines a log10 expression ratio.
        yield g,vals


def freeze(raw, frozen):
    fits=read_json(frozen)
    pos={g:i for i,g in enumerate(fits["genes"])}
    clock,y=observed(raw,"Waters",24.,set(pos))
    half=replacement(raw)
    panels={}
    for assay in ("FTICR","Powerblot"):
        genes=sorted({g for g,_ in rows(raw,assay,False)} & pos.keys())
        cubes=methods(fits,[pos[g] for g in genes])
        predictions={}
        for key in ("entry","half_entry","donor","half_donor","constant"):
            rna=cubes[key]
            predictions[key+"_instant"]=interpolate(GRID,rna,HOURS)
            for tag,tau in [("6h",6.),("24h",24.),("48h",48.),("measured",np.array([half.get(g,24.) for g in genes]))]:
                predictions[key+"_"+tag]=interpolate(GRID,protein_curve(rna,tau),HOURS)
        matched=[g for g in genes if g in y and np.isfinite(y[g]).all()]
        if matched:
            rna=np.stack([np.interp(GRID,clock,y[g]) for g in matched])
            conditional={}
            conditional["measured_rna_instant"]=interpolate(GRID,rna,HOURS)
            for tag,tau in [("6h",6.),("24h",24.),("48h",48.),("measured",np.array([half.get(g,24.) for g in matched]))]:
                conditional["measured_rna_"+tag]=interpolate(GRID,protein_curve(rna,tau),HOURS)
        else:
            conditional={}
        panels[assay]={"genes":genes,"ly":[g for g in genes if g in half],"measured_RNA_genes":matched,
                       "standalone":{k:v.tolist() for k,v in predictions.items()},
                       "conditional":{k:v.tolist() for k,v in conditional.items()}}
    return {"predictions":panels,"sources":{p.name:digest(p) for p in (raw/"ly-basal.tgz",raw/"waters-s3",raw/"waters-matrix.gz",frozen)}}


def score(raw, lock, expected):
    if digest(lock)!=expected:
        raise ValueError("Frozen protein forecasts differ")
    saved=read_json(lock)
    if digest(raw/"waters-s3")!=saved["sources"]["waters-s3"]:
        raise ValueError("Source workbook changed")
    reports={}
    for assay,fit in saved["predictions"].items():
        obs=defaultdict(list)
        for g,v in rows(raw,assay,True):
            if np.isfinite(v).all():
                obs[g].append(v)
        means={g:np.median(v,axis=0) for g,v in obs.items()}
        scores={}
        for panel,source in (("all",fit["genes"]),("with_RNA",fit["measured_RNA_genes"]),("measured_turnover",fit["ly"])):
            genes=[g for g in source if g in means]
            if not genes:
                continue
            values=np.array([means[g] for g in genes])
            predictions={}
            for tier,roster in (("standalone",fit["genes"]),("conditional",fit["measured_RNA_genes"])):
                if not set(genes)<=set(roster):
                    continue
                indices=[roster.index(g) for g in genes]
                for k,v in fit[tier].items():
                    loss=abs(np.asarray(v)[indices]-values)
                    predictions[k]={"mae":float(loss.mean()),"late_mae":float(loss[:,4:].mean())}
            scores[panel]={"n":len(genes),"methods":predictions}
        reports[assay]=scores
    return {"forecast_sha256":expected,"results":reports}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["freeze","score"])
    for k in ("raw","weights","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--expected")
    a=p.parse_args()
    output=freeze(a.raw,a.weights) if a.mode=="freeze" else score(a.raw,a.weights,a.expected)
    write_json(a.output,output)
    print(digest(a.output))

"""Test fixed H1 donor forecasts on Keshet & Benvenisty's independent cell states."""
import argparse
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from competitive_arc_reference import digest
from competitive_arc_reference_kolf import EXTERNAL_TARGETS, ranks
from competitive_arc_reference_pds import compare_ranks
from competitive_crispri import dump


def evaluate(observed,targets,genes,bank):
    complete=np.isfinite(observed).all(axis=0)
    if complete.sum()<3:raise ValueError("Fewer than three complete readouts")
    y=observed[:,complete]
    gene_axis=np.array(genes)[complete]
    scores={}
    for key,x in bank.items():
        if not np.isfinite(x[:,complete]).all():raise ValueError("Missing sealed predictions")
        x=x[:,complete]
        per=ranks(y,x,targets,gene_axis)
        correlations=[]
        for i,t in enumerate(targets):
            mask=gene_axis!=t
            a=x[i,mask];b=y[i,mask]
            correlations.append(float(np.corrcoef(a,b)[0,1]) if np.ptp(a)>0 and np.ptp(b)>0 else None)
        corr=[v for v in correlations if v is not None]
        scores[key]=dict(mean_pds=float(per.mean()),top1=int((per==1).sum()),per_target=dict(zip(targets,per)),
                         correlations=correlations,mean_correlation=float(np.mean(corr)) if corr else None)
    return dict(n_common_genes=int(complete.sum()),n_targets=len(targets),targets=targets,scores=scores)


def author_table(path,targets,genes):
    # The supplements provide effect estimates for all tested pairs. Significance never selects a readout.
    rows={t:i for i,t in enumerate(targets)};cols={g:j for j,g in enumerate(genes)}
    values=np.full((len(targets),len(genes)),np.nan)
    seen=set();duplicates=set()
    book=load_workbook(path,read_only=True,data_only=True)
    sheet=book.active;entries=sheet.values
    columns=next(row for row in entries if "response_id" in row)
    g,t,b=[columns.index(s) for s in ("response_id","grna_group","log_2_fold_change")]
    for record in entries:
        i=rows.get(record[t]);j=cols.get(record[g])
        if i is None or j is None:continue
        k=(i,j)
        if k in seen:duplicates.add(k);continue
        seen.add(k)
        try:values[k]=float(record[b])
        except (ValueError,TypeError):pass
    book.close()
    for k in duplicates:values[k]=np.nan
    return values


def effects(forecast):
    with np.load(forecast) as stored:
        targets=stored["targets"].tolist();genes=stored["genes"].tolist()
        if targets!=list(EXTERNAL_TARGETS):raise ValueError("Unexpected external intervention set")
        banks={n:stored[n] for n in stored.files if n.endswith("_gain")}
        banks["shared_H1_training_mean"]=np.tile(stored["training_mean"],(len(targets),1))
        banks["zero"]=np.zeros_like(banks["shared_H1_training_mean"])
        primary=stored["selected"].item()+"_selected_gain"
    return targets,genes,banks,primary


def score(forecast,mode,paths,out):
    targets,genes,bank,primary=effects(forecast)
    results={}
    for p in paths:
        if mode=="authors":
            name={"Keshet-mmc6.xlsx":"primed_sceptre","Keshet-mmc11.xlsx":"naive_sceptre"}[p.name]
            values=author_table(p,targets,genes)
            sets={name:values}
        else:
            with np.load(p) as z:
                if z["genes"].tolist()!=genes or z["targets"].tolist()!=targets:raise ValueError("Wrong prepared receiving axes")
                sets={k:z[k] for k in z.files if k not in ("genes","targets","counts")}
        for name,values in sets.items():
            tested=np.isfinite(values).any(axis=1)
            if tested.sum()<2:continue
            scored=evaluate(values[tested],np.array(targets)[tested].tolist(),genes,
                            {k:v[tested] for k,v in bank.items()})
            scored["paired"]={k:compare_ranks(scored["scores"][primary]["per_target"],s["per_target"])
                              for k,s in scored["scores"].items() if k!=primary}
            results[name]=scored
    dump(out,dict(primary=primary,bank_sha256=digest(forecast),input_sha256={p.name:digest(p) for p in paths},states=results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("authors","cells"))
    p.add_argument("forecast",type=Path);p.add_argument("out",type=Path);p.add_argument("paths",nargs="+",type=Path)
    a=p.parse_args();score(a.forecast,a.mode,a.paths,a.out)

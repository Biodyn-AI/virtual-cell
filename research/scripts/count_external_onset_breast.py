"""Test fixed donor-trained live-count forecasts in six independent breast cancer screens."""
import argparse
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import minimize
from scipy.special import expit

from count_external_onset import donor_at_dose, forecast, library, observed, past, summarize
from count_external_onset_source import checked, gutu, series
from hms48_source import digest
from lineage_clock import load,save

FILES = {
    "20220204_DR_HCC1143.xlsx":"57524f456d7077b13fb6664379c954a79be48a0e0d2ead5318a46ceaed78a697",
    "20220204_DR_HCC1806.xlsx":"88ccb0700a89e6b9d8d5e949cc512f19bb10ac35a63b432480fdbcbe9af07481",
    "20220204_DR_MDAMB231.xlsx":"bd2827a19f93bcbf5ca10084d04e8e79b1a42f0547950578a3768e6544d06e36",
    "20220317_DR_HCC1143.xlsx":"dceb3c54d0554cf54f8b9eded18ca9ba7c9da73c0965fd7b82b68ca91671dbad",
    "20220317_DR_HCC1806.xlsx":"08ad3bf50624128d1f80e4e6428a8405b442ff8bf56de56f2b97330b3db06a64",
    "20220317_DR_MDAMB468.xlsx":"de7e711398239b3b04641597881faf5d6bc5d823b510e24a4c19285035db369d",
}
COMPONENTS=("same_dose_peer","neighbor_dose","trend16","peer_rate_adjusted")


def count_headers(header):
    # The MDA-MB-231 export repeats all 48 well labels in its second block.
    # The authors' analysis consumes the leading count block. Other exports
    # name the trailing image-standard-deviation columns explicitly.
    n=(len(header)-2)//2
    if n and tuple(header[2:2+n])==tuple(header[2+n:]):
        return header[:2+n]
    return header


def source(raw):
    curves=[]
    for file,sha in FILES.items():
        book=load_workbook(checked(raw,(file,sha)),read_only=True,data_only=True)
        for sheet in ("CellNr_1","CellNr_2"):
            rows=iter(book[sheet].values)
            preamble=[]
            for head in rows:
                if head[0]=="Date Time":break
                preamble.append(str(head[0]))
            if not any("Nucleus Count (Per Image)" in v for v in preamble):
                raise ValueError(f"Missing nuclear count metric in {file}/{sheet}")
            rows=[r for r in rows if isinstance(r[1],(int,float))]
            t=[r[1] for r in rows]
            seen=set()
            for i,label in enumerate(count_headers(head)):
                if not isinstance(label,str) or "Std Dev" in label:continue
                hit=re.fullmatch(r'([A-Za-z0-9-]+) ([\d.eE+-]+) µM \(([A-H]\d+)\)',label)
                if not hit:continue
                drug,dose,well=hit.groups()
                if well in seen:raise ValueError(f"Repeated physical well {file}/{sheet}/{well}")
                seen.add(well)
                if drug in ("5-FU","5-Fluorouracil"):drug="5FU"
                curves.append(series(file.replace("_DR_","_")[:-5],drug,dose,sheet+":"+well,t,[r[i] for r in rows]))
        book.close()
    return curves


def reference_values(target,panel):
    peers=[r for r in panel if r is not target and r["drug"]==target["drug"] and r["dose"]==target["dose"] and r["well"]!=target["well"]]
    levels=defaultdict(list)
    for r in panel:
        if r["drug"]==target["drug"] and r["dose"]!=target["dose"]:
            levels[r["dose"]].append(r)
    if not peers or not levels:
        raise ValueError("Need a distinct same-dose well and flanking or neighboring dose")
    slope=target["pred"]["trend16"]
    doses=sorted(levels)
    def interpolate(get):
        return float(np.interp(np.log(target["dose"]),np.log(doses),[np.mean([get(r) for r in levels[d]]) for d in doses]))
    peer=float(np.mean([r["truth"] for r in peers]))
    nbr=interpolate(lambda r:r["truth"])
    peer_adj=slope+float(np.mean([r["truth"]-r["pred"]["trend16"] for r in peers]))
    nbr_adj=slope+interpolate(lambda r:r["truth"]-r["pred"]["trend16"])
    return dict(same_dose_peer=peer,neighbor_dose=nbr,peer_neighbor_mean=(peer+nbr)/2,
                peer_rate_adjusted=peer_adj,neighbor_rate_adjusted=nbr_adj,
                peer_half_adjusted=(peer+peer_adj)/2,neighbor_half_adjusted=(nbr+nbr_adj)/2)


def fixed_weights(matrix,truth,unit_weight):
    candidates=[]
    for a in range(11):
        for b in range(11-a):
            for c in range(11-a-b):
                weights=np.array([a,b,c,10-a-b-c])/10
                candidates.append((float(unit_weight@abs(matrix@weights-truth)),tuple(weights)))
    return min(candidates)[1]


def fit(raw_scores):
    rows=[r for r in load(raw_scores)["well_results"] if r["study"].startswith("Gutu")]
    grouped=defaultdict(list)
    for r in rows:grouped[r["study"],r["origin"]].append(r)
    for panel in grouped.values():
        for r in panel:r["pred"].update(reference_values(r,panel))
    freq=defaultdict(int)
    for r in rows:freq[r["study"],r["origin"],r["drug"]]+=1
    w=np.array([1/freq[r["study"],r["origin"],r["drug"]] for r in rows]); w/=w.sum()
    matrix=np.array([[r["pred"][c] for c in COMPONENTS] for r in rows])
    y=np.array([r["truth"] for r in rows]); weights=fixed_weights(matrix,y,w)
    event=np.array([r["truth"]<=r["sharp_threshold"] for r in rows],float)
    for r,v in zip(rows,matrix@weights):r["pred"]["source_blend"]=float(v)
    fits={}
    for method in ["trend16","damped_acceleration","stanford_neighbors","stanford_ridge","same_dose_peer","neighbor_dose","source_blend"]:
        x=np.array([-r["pred"][method] for r in rows])
        def objective(beta):
            z=beta[0]+beta[1]*x
            return w@(np.logaddexp(0,z)-event*z)+.001*(beta@beta)
        opt=minimize(objective,[-2,1],bounds=[(-10,5),(0,20)],method="L-BFGS-B",tol=1e-11)
        if not opt.success:raise ValueError(opt.message)
        fits[method]=opt.x.tolist()
    return dict(weights=list(weights),components=COMPONENTS,sigmoids=fits,
                gutu_prevalence=float(w@event),training_rows=len(rows),source_sha256=digest(raw_scores))


def freeze(raw,raw_scores):
    fit_result=fit(raw_scores)
    learnt=library(raw)
    donors=gutu(raw,0)
    donor_cache={}
    observations=[]
    for c in source(raw):
        key=c["drug"],c["dose"]
        if key not in donor_cache:
            refs=[donor_at_dose([r for r in donors if r["study"]==s],*key) for s in ("Gutu_dose","Gutu_stability")]
            donor_cache[key]=[v for v in refs if v is not None]
        for origin in (24,48,60):
            if c["times"][-1]<origin+24:continue
            prefix=past(c["times"],c["values"],origin)
            pred,_=forecast(prefix,origin,donor_cache[key],learnt)
            features,labels,scale,_,_=learnt
            distances=np.sum(((features-np.diff(prefix))/scale)**2,axis=1)
            neighbors=np.argsort(distances,kind="stable")[:48]
            probs=dict(stanford_neighbors_raw=float(np.average(labels[neighbors]<=np.log2(.7),weights=1/(.1+np.sqrt(distances[neighbors])))),
                       stanford_prevalence=float(np.mean(labels<=np.log2(.7))))
            observations.append(dict(study=c["study"],drug=key[0],dose=key[1],well=c["well"],origin=origin,
                                     pred=pred,prob=probs))
    return dict(fit=fit_result,rows=observations)


def discrimination(probs,truth):
    probs,truth=np.asarray(probs),np.asarray(truth,bool)
    order=np.argsort(-probs,kind="stable")
    sorted_p=probs[order]; sorted_y=truth[order]
    # Precision is measured after each tied set of forecasts; ties never depend on well order.
    end=np.r_[np.flatnonzero(np.diff(sorted_p)!=0),len(probs)-1]
    hits=np.cumsum(sorted_y)[end]
    ap=float(np.sum(np.diff(np.r_[0,hits])*hits/(end+1))/truth.sum()) if truth.any() else None
    return dict(brier=float(np.mean((probs-truth)**2)),average_precision=ap,
                prevalence=float(truth.mean()),positive=int(truth.sum()),n=len(truth))


def score(raw,frozen):
    curves=source(raw)
    by_id={(r["study"],r["well"]):r for r in curves}
    panels=defaultdict(list); fit_result=frozen["fit"]
    for r in frozen["rows"]:
        c=by_id[r["study"],r["well"]]
        logs=observed(c["times"],np.log2(1+c["values"]),np.array([r["origin"],r["origin"]+24]))
        r["truth"]=float(np.diff(logs)[0])
        start=float(np.exp2(logs[0])-1)
        r["sharp_threshold"]=float(np.log2((.7*start+1)/(start+1))) if start>0 else None
        panels[r["study"],r["origin"]].append(r)
    for panel in panels.values():
        for r in panel:
            r["pred"].update(reference_values(r,panel))
            r["pred"]["source_blend"]=float(np.dot(fit_result["weights"],[r["pred"][c] for c in COMPONENTS]))
            r["prob"].update({m:float(expit(a-b*r["pred"][m])) for m,(a,b) in fit_result["sigmoids"].items()})
            r["prob"]["gutu_prevalence"]=fit_result["gutu_prevalence"]
            r["prob"]["deterministic_trend16"]=float(r["sharp_threshold"] is not None and r["pred"]["trend16"]<=r["sharp_threshold"])
            r["prob"]["persistence"]=0.
    metrics={}
    for clock in (24,48,60):
        rows=[r for r in frozen["rows"] if r["origin"]==clock]
        truth=[r["sharp_threshold"] is not None and r["truth"]<=r["sharp_threshold"] for r in rows]
        metrics[str(clock)]={"point":summarize(rows),"risk":{m:discrimination([r["prob"][m] for r in rows],truth) for m in rows[0]["prob"]},
                             "by_acquisition":{s:summarize(p) for (s,h),p in panels.items() if h==clock},
                             "gutu_matches":summarize([r for r in rows if "donor_rate" in r["pred"]])}
    return {"metrics":metrics,"rows":frozen["rows"]}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["freeze","score"]);cli.add_argument("raw",type=Path)
    cli.add_argument("reference",type=Path);cli.add_argument("output",type=Path)
    args=cli.parse_args()
    payload=freeze(args.raw,args.reference) if args.stage=="freeze" else score(args.raw,load(args.reference))
    save(args.output,dict(**payload,reference_sha256=digest(args.reference)))

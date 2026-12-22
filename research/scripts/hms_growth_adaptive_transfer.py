"""Test fast/slow MCF10A growth rules at offset forecast origins and in other laboratory assays."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from hms_growth_adaptive import CAP,at,fold,forecasts,prefix
from hms_growth_adaptive_selection import select_curve
from hms_vehicle_growth_data import digest
from lfct_fields import physical_clock,xml_view
from lineage_clock import load,save
from min_sorted_growth import supported_count

CLEMSON=(102,103,104,107,110,111,113)
ORIGINS=(24,30,42,48,54,66)


def rule(times,counts,origin,targets):
    t,c=prefix(times,counts,origin)
    pred=forecasts(t,c,targets)
    w=min(12.,(t[-1]-t[0])/2)
    early,recent=np.diff(np.interp(t[-1]-w*np.array([2.,1.,0.]),t,np.log(c+.5)))/w
    regime="recent_capped" if recent>=.85*CAP and recent>=.9*early else "recent_linear"
    clock="recent_capped" if origin<=30 else "recent_linear" if origin<=60 else "history_selected"
    pred["history_selected"],_=select_curve(t,c,targets)
    pred.update(prefix_regime=pred[regime],protocol_clock=pred[clock])
    return {**pred,"regime":regime,"clock_method":clock}


def pooled_fold(curves,when,target):
    a=[at(c,when,True) for c in curves]
    b=[at(c,target) for c in curves]
    return float(np.sum(np.array(b)+.5)/np.sum(np.array(a)+.5)) if curves and None not in a+b else None


def prepare(base,sorted_path,clemson,clocks):
    curves={}
    for run,plates in base["Harvard"].items():
        for plate,conditions in plates.items():
            for name,c in conditions.items():
                curves["|".join(("Harvard",run,plate,name))]=c
    for f,c in base["Min"].items():
        curves["|".join(("Min",f.split("_")[1],f,"unsorted"))]=c
    sorted_mat=loadmat(sorted_path)
    for arm in ("high","low"):
        for index,counts in enumerate(sorted_mat["cellcount_p21"+arm],1):
            t=sorted_mat["xtime"].ravel()
            finite=np.isfinite(counts)&(counts>0)
            curves[f"Min_sorted|{index}|{arm}_{index}|{arm}"]={"hours":t[finite].tolist(),"counts":counts[finite].astype(float).tolist()}
    metadata=load(clocks)
    raw_hashes={sorted_path.name:digest(sorted_path),clocks.name:digest(clocks)}
    for index in CLEMSON:
        field=f"FLD_{index}"
        raw=clemson/f"MCF10A__20__Annotation__{field}.xml.gz"
        if physical_clock(metadata[field])!=15 or metadata[field]["n_frames"]!=385:
            raise ValueError("Clemson field lacks a validated four-day scope")
        view=xml_view(raw,15,96)
        well=metadata[field]["well"]
        curves[f"Clemson|{well}|{field}|standard"]={k:view[k] for k in ("hours","counts")}
        raw_hashes[raw.name]=digest(raw)
    return {"curves":curves,"source_sha256":{**base["sha256"],**raw_hashes}}


def freeze(panel):
    frozen={}
    for key,c in panel["curves"].items():
        runs={}
        for origin in ORIGINS:
            if c["hours"][-1]<origin+24 or not c["hours"][0]<origin:
                continue
            t,counts=prefix(c["hours"],c["counts"],origin)
            if origin-t[-1]>3.5:
                continue
            estimates=rule(t,counts,origin,[origin+24])
            runs[str(origin)]={"time":float(t[-1]),"count":float(counts[-1]),"regime":estimates.pop("regime"),
                    "clock_method":estimates.pop("clock_method"),"pred":{k:v[0] for k,v in estimates.items()}}
        frozen[key]=runs
    return {"forecasts":frozen,"source_sha256":panel["source_sha256"]}


def score(panel,reg):
    if panel["source_sha256"]!=reg["source_sha256"]:
        raise ValueError("Trajectory source changed")
    curves=panel["curves"]
    lookup=defaultdict(lambda:defaultdict(list))
    for key,c in curves.items():
        lab,run,site,condition=key.split("|")
        lookup[lab,condition][run].append((site,c))
    groups=defaultdict(list)
    for key,by_origin in reg["forecasts"].items():
        lab,run,site,condition=key.split("|")
        control=curves.get("|".join((lab,run,site,"vehicle")))
        for origin,f in by_origin.items():
            h=int(origin)+24
            target=(supported_count(np.asarray(curves[key]["hours"]),curves[key]["counts"],h) if lab=="Min_sorted" else at(curves[key],h))
            if target is None:
                continue
            pred=dict(f["pred"]);anchor=f["count"]+.5
            donors={w:v for w,v in lookup[lab,condition].items() if w!=run}
            direct=[];pooled=[];matched=[]
            for w,sites in sorted(donors.items()):
                usable=[]
                for name,c in sites:
                    if lab=="Min_sorted" and supported_count(np.array(c["hours"]),c["counts"],h) is None:
                        continue
                    value=fold(c,f["time"],h)
                    if value is not None:
                        usable.append((name,c,value))
                if not usable:
                    continue
                direct.append(np.mean(np.log([v for _,_,v in usable])))
                pooled.append(np.log(pooled_fold([c for _,c,_ in usable],f["time"],h)))
                if lab=="Min":
                    same=[v for name,_,v in usable if name.split("_")[-1]==site.split("_")[-1]]
                    matched.extend(np.log(same))
            for m,folds in (("matched_peers",direct),("pooled_peers",pooled),("same_site_peers",matched)):
                if folds:
                    pred[m]=max(0.,anchor*np.exp(np.mean(folds))-.5)
            if control is not None and condition!="vehicle":
                value=fold(control,f["time"],h)
                if value is not None:
                    pred["same_run_vehicle"]=max(0.,anchor*value-.5)
            groups["|".join((lab,run,condition,origin,str(h)))].append({"site":site,"truth":target,"pred":pred,
                     "donor_wells":len(direct),"regime":f["regime"],"clock_method":f["clock_method"]})
    report,aggregates={},defaultdict(list)
    for key,sites in groups.items():
        lab,run,cond,o,h=key.split("|")
        need=2 if lab in ("Min","Harvard") else 1
        if len(sites)!=need:
            continue
        truth=float(np.mean([v["truth"] for v in sites]))
        error={m:float(np.log2((np.mean([v["pred"][m] for v in sites])+.5)/(truth+.5)))
               for m in set.intersection(*(set(v["pred"]) for v in sites))}
        report[key]={"sites":sites,"observed":truth,"signed_log2":error}
        group="treated" if "@" in cond else cond
        aggregates["|".join((lab,group,o,h))].append((run,cond.split("@")[0],error))
    summary={}
    for group,rows in aggregates.items():
        output={}
        for m in sorted({k for _,_,error in rows for k in error}):
            drugs=defaultdict(lambda:defaultdict(list))
            for run,name,error in rows:
                if m in error:
                    drugs[run][name].append(abs(error[m]))
            by_run={run:float(np.mean([np.mean(v) for v in items.values()])) for run,items in drugs.items()}
            output[m]={"log2_mae":float(np.mean(list(by_run.values()))),"by_run":by_run,
                       "n":sum(len(v) for items in drugs.values() for v in items.values())}
        summary[group]=output
    return {"summary":summary,"outcomes":report}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="stage",required=True)
    for cmd,keys in (("prepare",("base","sorted_mat","clemson","clocks","out")),("freeze",("panel","out")),("score",("panel","frozen","out"))):
        x=modes.add_parser(cmd)
        for k in keys:
            x.add_argument(k,type=Path)
    a=p.parse_args()
    if a.stage=="prepare":
        output=prepare(load(a.base),a.sorted_mat,a.clemson,a.clocks)
    elif a.stage=="freeze":
        output=freeze(load(a.panel))
    else:
        output=score(load(a.panel),load(a.frozen))
        output["frozen_sha256"]=digest(a.frozen)
    save(a.out,output)

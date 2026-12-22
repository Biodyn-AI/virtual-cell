"""Test the growth observation model on additional minimally dosed physical wells at 48 h."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from hms48_origin import ROLLING, TAGGED, make_predictions, source, workbook
from hms_vehicle_growth import euler_lotka
from hms_vehicle_growth_data import digest
from lfct_growth_model import araujo_cycles
from lineage_clock import load, save


COLUMNS=["Assay Plate","Time Point (hr)","Assay Well","DrugName","Small Mol Concentration (uM)",
         "Total Cell Count After Treatment"]


def minimum_series(rows, until, controls=False):
    levels={};wells=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for plate,h,well,drug,dose,count in rows:
        dose,h=float(dose),float(h)
        if h>until or (drug=="-" and not controls):
            continue
        if drug!="-" and dose<=0:
            continue
        levels[drug]=min(levels.get(drug,np.inf),dose)
        if dose==levels[drug]:
            wells[plate,drug,dose][h][well].append(float(count))
    outputs=defaultdict(dict)
    for (plate,drug,dose),visits in sorted(wells.items()):
        if levels[drug]!=dose:
            continue
        times=sorted(visits); ids=sorted(visits[times[0]])
        if not all(sorted(visits[t])==ids for t in times):
            raise ValueError("Low-dose physical well identities change across visits")
        outputs[plate][drug]={"hours":times,"counts":[float(np.mean([np.mean(visits[t][w]) for w in ids])) for t in times],"well_ids":ids}
    return dict(outputs),levels


def freeze(raw,results):
    old=load(results/"hms_vehicle_growth_prefix.json.gz")["recordings"]
    fixed=load(results/"hms48_origin_scores.json.gz")
    rate=np.mean(list(fixed["fixed_hourly_rates"][TAGGED].values()))
    london=euler_lotka(araujo_cycles()); records={}
    for n in ROLLING:
        file=source(raw,n)
        if digest(file)!=old[n]["source_sha256"]:raise ValueError("Workbook mismatch")
        curves,doses=minimum_series(workbook(file,COLUMNS),24)
        if len(doses)!=8 or len(curves)!=2:raise ValueError("Incomplete eight-compound panel")
        m=len(old[n]["hours"]); by_plate={}
        for p,drugs in curves.items():
            rows={}
            for d,q in drugs.items():
                ts,y=q["hours"][:m],q["counts"][:m]
                offset=.5 if min(y)==0 else 0.
                shifted=np.array(y)+offset
                pred,_=make_predictions(ts,shifted,london)
                calibrated,_=make_predictions(ts,shifted,rate,"fixed_tagged")
                methods=("London","London_visible","London_vis24","constant","full_early_exp")
                estimates={k:pred[k][-1]*y[-1]/shifted[-1] for k in methods}
                estimates.update({k:calibrated[k][-1]*y[-1]/shifted[-1] for k in ("fixed_tagged","fixed_tagged_visible")})
                estimates["full_early_linear"]=max(.01,y[-1]+(48-ts[-1])*(y[-1]-y[0])/(ts[-1]-ts[0]))
                rows[d]={"hours":ts,"counts":y,"well_ids":q["well_ids"],"predictions":estimates}
            by_plate[p]=rows
        records[n]={"doses":doses,"plates":by_plate,"raw_sha256":digest(file)}
    return {"recordings":records,"fixed_reference_sha256":digest(results/"hms48_origin_scores.json.gz")}


def at(series,h,logarithmic):
    t,y=series["hours"],series["counts"]
    if not t[0]<=h<=t[-1] or min(y)<=0:raise ValueError("Cannot interpolate the donor curve")
    val=np.interp(h,t,np.log(y) if logarithmic else y)
    return float(np.exp(val) if logarithmic else val)


def score(raw,locked,checksum):
    if digest(locked)!=checksum:raise ValueError("Changed drug forecasts")
    frozen=load(locked)["recordings"]
    observations={}
    for n in ROLLING:
        file=source(raw,n)
        if digest(file)!=frozen[n]["raw_sha256"]:raise ValueError("Changed source workbook")
        observations[n],_=minimum_series(workbook(file,COLUMNS),53,True)
    by_run={}
    for n in ROLLING:
        outcomes={}
        for d in sorted(frozen[n]["doses"]):
            aggregate=defaultdict(list);ys=[]
            for p,panel in frozen[n]["plates"].items():
                record=panel[d];h=record["hours"][-1];anchor=record["counts"][-1]
                full=observations[n][p][d]
                if full["counts"][:len(record["counts"])]!=record["counts"]:raise ValueError("Receiving prefix changed")
                ys.append(at(full,48,False))
                for k,v in record["predictions"].items():aggregate[k].append(v)
                ctrl=observations[n][p]["-"]
                aggregate["contemporaneous_vehicle"].append(anchor*at(ctrl,48,False)/at(ctrl,h,True))
                donor_folds=[]
                for j in ROLLING:
                    if j==n:continue
                    donor=[plate[d] for plate in observations[j].values()]
                    donor_folds.append(np.mean([at(s,48,False) for s in donor])/np.mean([at(s,h,True) for s in donor]))
                aggregate["aligned_other_drug_runs"].append(anchor*np.exp(np.mean(np.log(donor_folds))))
            y=float(np.mean(ys));pred={k:float(np.mean(v)) for k,v in aggregate.items()}
            outcomes[d]={"observed":y,"dose_uM":frozen[n]["doses"][d],"predictions":pred,
                         "absolute_log2_error":{k:float(abs(np.log2(v/y))) for k,v in pred.items()}}
        by_run[n]=outcomes
    methods=next(iter(by_run[ROLLING[0]].values()))["predictions"]
    errors={k:{n:[r["absolute_log2_error"][k] for r in by_run[n].values()] for n in ROLLING} for k in methods}
    return {"frozen_sha256":checksum,"outcomes":by_run,"summary":{k:{"mae":float(np.mean(list(r.values()))),
            "by_run":{n:float(np.mean(v)) for n,v in r.items()},
            "by_drug":{d:float(np.mean([by_run[n][d]["absolute_log2_error"][k] for n in ROLLING])) for d in by_run[ROLLING[0]]},
            "omit_one":{n:float(np.mean([v for j,v in r.items() if j!=n])) for n in ROLLING}} for k,r in errors.items()}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("freeze","score"))
    for k in ("raw","results","output"):p.add_argument(k,type=Path)
    p.add_argument("--locked",type=Path);p.add_argument("--sha256");args=p.parse_args()
    result=freeze(args.raw,args.results) if args.mode=="freeze" else score(args.raw,args.locked,args.sha256)
    save(args.output,result);print(digest(args.output))

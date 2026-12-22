"""Resolve repeated physical-well observations and bound the contribution of shared count transients."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from hms48_origin import ROLLING, excess, source, trailing_rate, visible_curve, workbook
from hms_vehicle_growth import euler_lotka
from hms_vehicle_growth_data import digest
from lfct_growth_model import araujo_cycles
from lineage_clock import load, save


def extract(path, latest, include_drugs):
    cols=["Assay Plate","Time Point (hr)","Assay Well","DrugName","Small Mol Concentration (uM)",
          "Total Cell Count After Treatment"]
    tracks=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for plate,h,well,drug,dose,count in workbook(path,cols):
        h=float(h)
        if h<=latest and (include_drugs or drug=="-"):
            tracks[plate,drug,float(dose)][h][well].append(float(count))
    doses=defaultdict(list)
    for plate,d,level in tracks:
        doses[plate,d].append(level)
    return {plate:{d:tracks[plate,d,max(levels)] for (p,d),levels in doses.items() if p==plate}
            for plate in sorted({p for p,d in doses})}, {d:max(v) for (p,d),v in doses.items()}


def panel(steps):
    output=defaultdict(list)
    repeated=0
    reversed_pairs=0
    lengths={len(v) for wells in steps.values() for v in wells.values()}
    if lengths not in ({1},{2}):
        raise ValueError("Incomplete or varying number of source rows per well")
    for h,wells in sorted(steps.items()):
        a=np.asarray(list(wells.values()))
        output["hours"].append(h)
        for key,stat in (("mean",a.mean()),("median",np.median(a.mean(axis=1))),
                         ("rank_low",a.min(axis=1).mean()),("rank_high",a.max(axis=1).mean()),
                         ("row0",a[:,0].mean()),("row_last",a[:,-1].mean())):
            output[key].append(float(stat))
        if a.shape[1]==2:
            repeated+=len(a)
            reversed_pairs+=int(np.sum(a[:,0]>a[:,1]))
    return dict(output, paired_count=repeated,first_gt_second=reversed_pairs)


def bounds(steps):
    times=sorted(steps)
    means={h:{w:np.mean(v) for w,v in wells.items()} for h,wells in steps.items()}
    pairs=[]
    for i,a in enumerate(times):
        for b in times[i+1:]:
            if b-a>6:
                break
            common=sorted(set(means[a])&set(means[b]))
            if not common:
                continue
            y0=np.array([means[a][w] for w in common]);y1=np.array([means[b][w] for w in common])
            pairs.append({"interval":[a,b],"earlier":float(y0.mean()),"later":float(y1.mean()),
                          "well_count":len(common),"wells_exceeding":int(np.sum(y1>2*y0)),
                          "mean_excess_fraction":excess(y0.mean(),y1.mean()),
                          "well_excess_fractions":[excess(x,y) for x,y in zip(y0,y1)]})
    # Tie break in favor of the longest interval, including wholly nonviolating runs.
    biggest=lambda opts:max(opts,key=lambda x:(x["mean_excess_fraction"],x["interval"][1]-x["interval"][0]))
    return {"initial":biggest([v for v in pairs if v["interval"][0]==times[0]]),"any_first_day":biggest(pairs)}


def component_predictions(times,counts,target,rate):
    c=np.array(counts)
    # A zero observed count remains the origin for forecasting. Only the fit
    # and log-rate calculation need a finite offset for zero-count series.
    shifted=c + (.5 if np.any(c==0) else 0.)
    if not c[-1]:
        return {k:0. for k in ("clock","recovery","trailing")}
    forecast,_=visible_curve(times,shifted,[target],rate,12)
    d=target-times[-1]
    return {"clock":float(c[-1]*np.exp(rate*d)), "recovery":float(c[-1]*forecast[0]/shifted[-1]),
            "trailing":float(c[-1]*np.exp(trailing_rate(times,shifted,12)*d))}


def freeze(raw,results):
    metadata=load(results/"hms_vehicle_growth_prefix.json.gz")["recordings"]
    output={}
    rate=euler_lotka(araujo_cycles())
    for n in ROLLING:
        p=source(raw,n)
        if digest(p)!=metadata[n]["source_sha256"]:
            raise ValueError("Rolling workbook changed")
        plates,doses=extract(p,24.,True)
        output[n]={"doses":doses,"plates":{}}
        for plate,arms in plates.items():
            outline=panel(arms["-"])
            clocks=outline["hours"]
            # Use the same complete paired rounds as the published aggregate.
            m=len(metadata[n]["hours"]);times=clocks[:m]
            preds={k:component_predictions(times,outline[k][:m],48,rate)
                   for k in ("mean","median","rank_high","rank_low","row0","row_last")}
            case={"bounds":{drug:bounds(steps) for drug,steps in arms.items()},"series":outline,
                  "predictions":preds,"origin_index":m-1}
            output[n]["plates"][plate]=case
    return {"recordings":output,"rate":rate,"source_sha256":{n:digest(source(raw,n)) for n in ROLLING}}


def score(raw,results,locked,expected):
    if digest(locked)!=expected:raise ValueError("Unrecognized physical-well forecasts")
    fitted=load(locked);records={};scores=defaultdict(list)
    official=load(results/"hms_vehicle_growth_observed48.json.gz")["recordings"]
    for n in ROLLING:
        data=fitted["recordings"][n]
        file=source(raw,n)
        if digest(file)!=fitted["source_sha256"][n]:raise ValueError("Rolling inputs changed")
        plates,_=extract(file,53.,False)
        rec={}
        forecasts=defaultdict(list);obs=[]
        for plate,arms in plates.items():
            before=data["plates"][plate]
            after=panel(arms["-"]); j=before["origin_index"]
            if any(after[k][:j+1]!=v[:j+1] for k,v in before["series"].items() if isinstance(v,list)):
                raise ValueError("Future data alter prior well observations")
            truth={k:float(np.interp(48,after["hours"],after[k])) for k in before["predictions"]}
            pred=before["predictions"]
            decomposed={}
            for mode in ("clock","recovery","trailing"):
                forecasts["mean_"+mode].append(pred["mean"][mode])
                forecasts["rank_"+mode].append((pred["rank_low"][mode]+pred["rank_high"][mode])/2)
                forecasts["slot_"+mode].append((pred["row0"][mode]+pred["row_last"][mode])/2)
            obs.append(truth["mean"])
            for k in truth:
                origin=before["series"][k][j]
                decomposed[k]={"earliest":before["series"][k][0],"origin":origin,"observed":truth[k],
                               "predicted_clock":pred[k]["clock"],"missed":truth[k]-pred[k]["clock"]}
            rec[plate]={"rows_at_origin":before["series"]["paired_count"],"row0_larger":after["first_gt_second"],
                        "pairs_including_future":after["paired_count"],"observed_48":decomposed}
        y=float(np.mean(obs));reduced={k:float(np.mean(v)) for k,v in forecasts.items()}
        for k,v in reduced.items():scores[k].append(abs(np.log2(v/y)))
        records[n]={"plates":rec,"official":official[n]["observed"][-1],"arithmetic_well_mean":y,
                    "predictions":reduced}
    return {"forecast_sha256":expected,"recordings":records,"mae":{k:float(np.mean(v)) for k,v in scores.items()}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("mode",choices=("freeze","score"))
    for name in ("raw","results","output"):p.add_argument(name,type=Path)
    p.add_argument("--locked",type=Path);p.add_argument("--sha256")
    args=p.parse_args()
    value=freeze(args.raw,args.results) if args.mode=="freeze" else score(args.raw,args.results,args.locked,args.sha256)
    save(args.output,value); print(digest(args.output))

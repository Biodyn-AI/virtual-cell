"""Freeze and score forecasts of nuclear counts with no death-channel input."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from count_external_onset_source import ector,gutu,stanford
from lineage_clock import load,save

ORIGINS=(24,48,72)
SHARP=np.log2(.7)


def observed(times, logs, clocks):
    """Use the last frame on or before every requested clock."""
    idx=np.searchsorted(times,clocks,side="right")-1
    if np.min(idx)<0 or np.max(clocks)>times[-1]+1e-8:
        raise ValueError("Requested forecast window not covered")
    return logs[idx]


def past(times, values, hour):
    return observed(times,np.log2(1+values),hour+np.array([-24,-16,-8,0]))


def local(prefix):
    rates=np.diff(prefix)
    projected=3*rates[-1]+(rates[-1]-rates[-2])*(.5+.75+.875)
    n0,n1=np.exp2(prefix[1])-1,np.exp2(prefix[-1])-1
    return dict(persistence=0.,trend8=3*rates[-1],trend16=1.5*(prefix[-1]-prefix[1]),
                trend24=prefix[-1]-prefix[0],linear16=np.log2(max(0.,n1+1.5*(n1-n0))+1)-prefix[-1],
                damped_acceleration=float(np.clip(projected,-6,6)))


def aligned(prefix, donor, hour):
    costs=[]
    for lag in (0,-4,4,-8,8,-12,12):
        clocks=hour+lag+np.array([-24,-16,-8,0])
        if clocks[0]<donor[0,0] or hour+lag+24>donor[-1,0]:
            continue
        reference=np.interp(clocks,donor[:,0],donor[:,1])
        cost=sum((np.diff(reference)-np.diff(prefix))**2)+(.01*lag/4)**2
        costs.append((cost,abs(lag),lag))
    lag=min(costs)[2]
    delta=np.diff(np.interp([hour+lag,hour+lag+24],donor[:,0],donor[:,1]))[0]
    return delta,lag


def donor_at_dose(curves, drug, dose):
    by_dose=defaultdict(list)
    for r in curves:
        if r["drug"]==drug:
            by_dose[r["dose"]].append(r)
    doses=sorted(by_dose)
    if not doses or not doses[0]<=dose<=doses[-1]:
        return None
    left=max(d for d in doses if d<=dose)
    right=min(d for d in doses if d>=dose)
    wells=by_dose[left]+by_dose[right]
    grid=np.arange(np.ceil(max(r["times"][0] for r in wells)),np.floor(min(r["times"][-1] for r in wells))+1)
    def curve(d):
        return np.mean([np.interp(grid,r["times"],np.log2(r["values"]+1)) for r in by_dose[d]],axis=0)
    if left==right:
        logs=curve(left)
    else:
        fraction=np.log(dose/left)/np.log(right/left)
        logs=(1-fraction)*curve(left)+fraction*curve(right)
    return np.column_stack([grid,logs])


def library(raw):
    times,curves=stanford(raw)
    source=[]
    for hour in np.arange(24, times[-1]-24+1, 8):
        ticks=hour+np.array([-24,-16,-8,0,24])
        ix=np.searchsorted(times,ticks)
        if not np.array_equal(times[ix],ticks):continue
        logs=np.log2(curves[:,ix]+1)
        x=np.diff(logs[:,:4],axis=1)
        y=logs[:,-1]-logs[:,-2]
        source.append(np.column_stack([x,y]))
    points=np.concatenate(source)
    x,y=points[:,:3],points[:,3]
    scale=np.maximum(np.std(x,axis=0),1e-6)
    center=np.mean(x,axis=0)
    z=np.clip((x-center)/scale,-5,5)
    beta=np.linalg.solve(z.T@z+24*np.eye(3),z.T@(y-y.mean()))
    return x,y,scale,center,beta


def forecast(prefix,hour,reference,learnt):
    x,y,scale,center,beta=learnt
    slopes=np.diff(prefix)
    dist=np.sum(((x-slopes)/scale)**2,axis=1)
    ix=np.argsort(dist,kind="stable")[:48]
    p=local(prefix)
    p["stanford_neighbors"]=float(np.average(y[ix],weights=1/(.1+np.sqrt(dist[ix]))))
    p["stanford_ridge"]=float(y.mean()+np.clip((slopes-center)/scale,-5,5)@beta)
    if reference:
        fixed=[np.diff(np.interp([hour,hour+24],r[:,0],r[:,1]))[0] for r in reference]
        shifted=[aligned(prefix,r,hour) for r in reference]
        p["donor_rate"]=float(np.mean(fixed))
        p["lagged_donor"]=float(np.mean([z[0] for z in shifted]))
        for key in ("donor_rate","lagged_donor"):
            p[key+"_trend16"]=(p[key]+p["trend16"])/2
        lag=[z[1] for z in shifted]
    else:lag=[]
    return p,lag


def freeze(raw):
    learnt=library(raw)
    all_runs={}
    for shift in (0,-2,2):
        curves=gutu(raw,shift)+ector(raw)
        study_names=sorted(set(r["study"] for r in curves))
        records=[]
        for study in study_names:
            donors=[s for s in study_names if s.startswith("Gutu") and s!=study]
            cache={}
            for r in [row for row in curves if row["study"]==study]:
                condition=(r["drug"],r["dose"])
                if condition not in cache:
                    refs=[donor_at_dose([v for v in curves if v["study"]==s],*condition) for s in donors]
                    cache[condition]=[c for c in refs if c is not None]
                for hour in ORIGINS:
                    try:prefix=past(r["times"],r["values"],hour)
                    except ValueError:
                        # The MCF10A first imaging frame occurs just after drug addition.
                        if hour==24 and 0<r["times"][0]<1:continue
                        raise
                    p,lag=forecast(prefix,hour,cache[condition],learnt)
                    records.append(dict(study=study,drug=condition[0],dose=condition[1],well=r["well"],
                                        origin=hour,pred=p,lag=lag))
        all_runs[str(shift)]=records
    return dict(stanford_windows=len(learnt[0]),clock_shifts=all_runs)


def summarize(records):
    methods=set.intersection(*(set(r["pred"]) for r in records))
    out={}
    for m in sorted(methods):
        err=defaultdict(lambda:defaultdict(list))
        sharp=defaultdict(lambda:defaultdict(list))
        tp=fp=fn=0
        for r in records:
            truth,pred=r["truth"],r["pred"][m]
            error=abs(truth-pred)
            err[r["drug"]][r["dose"]].append(error)
            threshold=r.get("sharp_threshold",SHARP)
            if threshold is not None and truth<=threshold:
                sharp[r["drug"]][r["dose"]].append(error)
                tp+=int(pred<=threshold);fn+=int(pred>threshold)
            else:fp+=int(threshold is not None and pred<=threshold)
        def balanced(values):
            return float(np.mean([np.mean([np.mean(v) for v in d.values()]) for d in values.values()]))
        out[m]=dict(mae=balanced(err),sharp_mae=balanced(sharp) if sharp else None,sharp_wells=tp+fn,
                    true_positive=tp,false_positive=fp,false_negative=fn,wells=len(records))
    return out


def score(raw,frozen):
    by_clock={}
    for shift,rows in frozen["clock_shifts"].items():
        curves=gutu(raw,int(shift))+ector(raw)
        lookup={(c["study"],c["drug"],c["dose"],c["well"]):c for c in curves}
        for r in rows:
            c=lookup[r["study"],r["drug"],r["dose"],r["well"]]
            ticks=np.array([r["origin"],r["origin"]+24])
            logs=observed(c["times"],np.log2(c["values"]+1),ticks)
            r["truth"]=float(logs[1]-logs[0])
            start=float(np.exp2(logs[0])-1)
            r["sharp_threshold"]=float(np.log2((.7*start+1)/(start+1))) if start>0 else None
        by_study={}
        for study in sorted(set(r["study"] for r in rows)):
            by_study[study]={}
            for hour in ORIGINS:
                panel=[r for r in rows if r["study"]==study and r["origin"]==hour]
                for r in panel:
                    others=[x for x in panel if x["drug"]==r["drug"] and x["well"]!=r["well"]]
                    peers=[x["truth"] for x in others if x["dose"]==r["dose"]]
                    if peers:r["pred"]["same_dose_peer"]=float(np.mean(peers))
                    levels=sorted(set(x["dose"] for x in others)-{r["dose"]})
                    if levels:
                        response=[np.mean([x["truth"] for x in others if x["dose"]==c]) for c in levels]
                        r["pred"]["neighbor_dose"]=float(np.interp(np.log(r["dose"]),np.log(levels),response))
                matched=[r for r in panel if "donor_rate" in r["pred"]]
                by_study[study][str(hour)]={"all":summarize(panel),"donor_range":summarize(matched),
                                            "by_drug":{d:summarize([r for r in matched if r["drug"]==d])
                                                       for d in sorted(set(r["drug"] for r in matched))}}
        by_clock[shift]=by_study
    return {"clock_shifts":by_clock,"well_results":frozen["clock_shifts"]["0"]}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["freeze","score"]);cli.add_argument("raw",type=Path)
    cli.add_argument("output",type=Path);cli.add_argument("--frozen",type=Path)
    args=cli.parse_args()
    if args.stage=="score" and not args.frozen:cli.error("Provide frozen prefix forecasts before scoring")
    save(args.output,freeze(args.raw) if args.stage=="freeze" else score(args.raw,load(args.frozen)))

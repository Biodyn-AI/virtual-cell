"""Check historical cross-date and strictly matured calibrations of live-only decline risk."""
from collections import defaultdict

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from count_live_transfer import event_metrics, history
from count_live_transfer_challenge import apply_logit, fit_logit
from count_live_transfer_external import curves, slopes, SYNONYMS
from death_benchmark_counts import aliases, match_name
from decline_balance_source import read_march


def harvard_curves(raw):
    output=[]
    for accession in (1408,1409,1410):
        for (drug,dose),plates in read_march(raw,accession).items():
            for name,time,values in plates:
                output.append(dict(study=str(accession+18901),drug=drug,dose=dose,well=name,
                                   times=time,values=values[:,0]))
    return output


def available(curve,clock):
    t,counts=curve["times"],curve["values"]
    origin,live,_=history(t,counts,counts,clock)
    if live[-1]<=0 or origin+24>t[-1]:
        return None
    ix=np.where((t>=max(t[0],origin-36))&(t<=origin))[0]
    # Repeated peaks use the most recent maximum to avoid inflating time since depletion.
    peak=ix[np.flatnonzero(counts[ix]==np.max(counts[ix]))[-1]]
    return dict(origin=origin,end_clock=origin+24,live=live.tolist(),study=curve["study"],drug=curve["drug"],
                dose=curve["dose"],well=curve["well"],peak_loss=float(np.log2((counts[peak]+1)/(live[-1]+1))),
                since_peak=float(origin-t[peak]))


def mature(rows,current,hold_drug):
    return [r for r in rows if r["study"]==current["study"] and r["end_clock"]<=current["origin"]
            and (r["drug"]!=current["drug"] or (not hold_drug and r["dose"]!=current["dose"]))]


def fit_adjustments(train):
    prevalence=(sum(r["event"] for r in train)+.5)/(len(train)+1)
    z=np.array([logit(np.clip(r["p"],1e-6,1-1e-6)) for r in train])
    y=np.array([r["event"] for r in train],float)
    # The Gaussian prior keeps the intercept finite in zero-event source windows.
    correction=brentq(lambda a: np.sum(expit(z+a)-y)+2*a,-30,30)
    x=np.array([[v,r["peak_loss"],r["since_peak"]] for v,r in zip(z,train)])
    return prevalence, correction, fit_logit(x[:,:1],y), fit_logit(x,y)


def calibration(raw,external_raw,bank):
    collections=curves(external_raw)+[("Harvard_plates",harvard_curves(raw))]
    output={}
    for clock in (40,64):
        prior_clock=clock-4
        target=[];past=[];historical=[]
        for collection,group in collections:
            refs=aliases({r["name"] for r in bank["landmarks"][str(prior_clock)]})
            excluded={match_name(alias,refs) for d in {r["drug"] for r in group} for alias in set(SYNONYMS.get(d,()))|{d}}
            def extract(mark,source_clock):
                rows=[]; original=[]
                for c in group:
                    r=available(c,mark)
                    if r is not None:
                        rows.append(dict(r,collection=collection));original.append(c)
                if not rows:
                    return []
                source=[r for r in bank["landmarks"][str(source_clock)] if r["name"] not in excluded]
                slopes(source,rows)
                for r,c in zip(rows,original):
                    r["p"]=r["p"]["three_slopes"]
                    r["event"]=bool(np.interp(r["end_clock"],c["times"],c["values"])<=.7*r["live"][-1])
                return rows
            target.extend(extract(clock,prior_clock))
            if collection=="Gutu":
                historical.extend(extract(prior_clock,prior_clock))
            if clock==64:
                past.extend(extract(36,36))
        adj={}
        def adjustment(train,r):
            key=tuple((v["study"],v["drug"],v["dose"],v["well"]) for v in train)
            if key not in adj:
                adj[key]=fit_adjustments(train)
            prevalence,offset,slope,peak=adj[key]
            z=logit(np.clip(r["p"],1e-6,1-1e-6))
            xx=np.array([[z,r["peak_loss"],r["since_peak"]]])
            return dict(prevalence=prevalence,intercept=float(expit(z+offset)),
                        calibrated_slope=float(apply_logit(slope,xx[:,:1])[0]),
                        peak_and_slope=float(apply_logit(peak,xx)[0]))

        for r in target:
            methods={"frozen_stanford":r["p"]}
            donors=[s for s in historical if s["study"]!=r["study"]]
            for key,rows in (("other_date",donors),("other_date_other_drug",[s for s in donors if s["drug"]!=r["drug"]])):
                if rows:
                    methods.update({key+"_"+k:v for k,v in adjustment(rows,r).items()})
            other=[s for s in donors if s["drug"]==r["drug"] and np.isclose(s["dose"],r["dose"])]
            if other:
                methods["historical_same_dose"]=np.mean([s["event"] for s in other])
            peers=[s for s in target if s["study"]==r["study"] and s["drug"]==r["drug"] and
                   s["dose"]==r["dose"] and s["well"]!=r["well"]]
            if peers:
                methods["current_same_dose_peer"]=np.mean([s["event"] for s in peers])
            if clock==64:
                for omit,label in ((False,"mature_other_dose"),(True,"mature_other_drug")):
                    earlier=mature(past,r,omit)
                    if earlier:
                        values=adjustment(earlier,r)
                        methods[label+"_prevalence"]=values["prevalence"]
                        methods[label+"_intercept"]=values["intercept"]
                        methods[label+"_and_date"]=.5*(methods["other_date_intercept"]+values["intercept"])
            r["methods"]=methods
        def summary(rows):
            methods=set.intersection(*(set(r["methods"]) for r in rows))
            return dict(n=len(rows),events=sum(r["event"] for r in rows),
                        metrics={m:event_metrics([r["methods"][m] for r in rows],[r["event"] for r in rows])
                                 for m in sorted(methods)})
        output[str(clock)]={"by_collection":{k:summary([r for r in target if r["collection"]==k]) for k,_ in collections},
                            "by_acquisition":{k:summary([r for r in target if r["study"]==k]) for k in sorted({r["study"] for r in target})},
                            "available_mature_counts":{k:sum("mature_other_dose_intercept" in r["methods"]
                                     for r in target if r["collection"]==k) for k,_ in collections}}
    return output

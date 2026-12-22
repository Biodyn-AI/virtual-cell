"""Calibrate Min reporter-history risks to a tracking-based prediction of a field's divisions."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit,logit

from lineage_clock import load,save
from min_count_residual import forecast as count_forecast
from min_visible_model import density_estimate,density_parameters,measure,probabilities
from min_visible_source import CALIBRATION,FIELDS,TEST

COMPARISONS=("history","level","binned_history","tracking")
ADJUSTMENTS=("tracking_anchor","half_tracking_anchor","availability_anchor")


def anchor(probabilities,target):
    if not len(probabilities) or not 0<target<len(probabilities):
        raise ValueError("The tracking target must be strictly between zero and the number of visible records")
    logits=logit(np.clip(probabilities,1.e-12,1-1.e-12))
    lo,hi=-80.,80.
    for _ in range(60):
        shift=(lo+hi)/2
        if expit(logits+shift).sum()<target:lo=shift
        else:hi=shift
    shift=(lo+hi)/2
    return expit(logits+shift),expit(logits+shift*.5)


def track_array(rows,hour):
    if not rows or not np.isfinite(hour) or not 6<=hour<=46:
        raise ValueError("Supply visible tracks and an elapsed imaging time of 6–46 hours")
    if len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Track IDs must be unique in a field")
    features=[]
    for i,r in enumerate(rows):
        obs=r["observed_hours"];seg=r["segment_hours"];age=r.get("age_hours")
        if not (0<=seg<=obs<=hour) or (age is not None and (not 0<=age<=hour or abs(age-obs)>1e-7)):
            raise ValueError("Track clocks disagree; known age requires a witnessed birth in the original track")
        readings=[r.get(k) for k in ("cdk2","prior_cdk2")]
        if any(v is not None and (not np.isfinite(v) or v<=0) for v in readings):
            raise ValueError("Reporter ratios must be positive and finite when supplied")
        features.append([i+1,-1 if age is None else age,obs,seg,*[np.nan if v is None else v for v in readings]])
    return np.asarray(features,float)


def predict_field(x,hour,models,fold):
    selected=list(models.values()) if fold=="external" else [models[fold]]
    outputs=[probabilities(x,hour,s) for s in selected]
    p={k:np.mean([v[k] for v in outputs],axis=0) for k in outputs[0]}
    p["tracking_anchor"],p["half_tracking_anchor"]=anchor(p["history"],p["tracking"].sum())
    p["availability_anchor"],_=anchor(p["history"],p["availability"].sum())
    return p


def public_forecast(document,models,fold):
    rows=document["tracks"];hour=document["hour"]
    p=predict_field(track_array(rows,hour),hour,models,fold)
    result={"horizon_hours":6,"reference_fold":fold,"visible_tracks":len(rows),
            "endpoint":"witnessed reciprocal division of each origin-visible track",
            "expected_origin_divisions":{m:float(p[m].sum()) for m in ("history","tracking","tracking_anchor")},
            "tracks":[{"id":r["id"],"history":float(p["history"][i]),"tracking":float(p["tracking"][i]),
                       "tracking_anchor":float(p["tracking_anchor"][i])} for i,r in enumerate(rows)]}
    if "count_donors" in document:
        donors=document["count_donors"]
        if not isinstance(donors,dict) or len(donors)<2 or fold in donors:
            raise ValueError("Supply comparable reference wells excluding the held well")
        sizes={len(sites) for sites in donors.values()}
        if len(sizes)!=1 or 0 in sizes:
            raise ValueError("Provide equally many comparable fields from every donor well")
        all_sites=[site for sites in donors.values() for site in sites]
        dn,de,dv=np.asarray([[site["current_count"],site["next_count"],site["origin_divisions"]]
                              for site in all_sites],float).T
        if not np.isfinite([dn,de,dv]).all() or np.any(dn<=0) or np.any(de<0) or np.any(dv<0) or np.any(dv>dn):
            raise ValueError("Invalid donor counts or origin-visible divisions")
        density=density_estimate(density_parameters(dn,de,True),len(rows),True)
        typical=density_estimate(density_parameters(dn,dv,False),len(rows),False)
        result["net_count"]={"density_only":density,"expected_nuclei":float(max(0,density+p["tracking_anchor"].sum()-typical))}
    return result


def bootstrap(field_visits,seed):
    # One multinomial multiplicity per distinct track ID retains all its visits.
    # Estimate each clock's mean independently before giving sites/clocks equal weight.
    n_clocks=len(field_visits)
    ids=np.unique(np.concatenate([r[0] for r in field_visits]))
    counts=np.zeros((len(ids),n_clocks))
    loss=np.zeros((len(ids),n_clocks,len(COMPARISONS)))
    for j,(track_ids,differences) in enumerate(field_visits):
        index=np.searchsorted(ids,track_ids)
        counts[index,j]=1
        loss[index,j,:]=differences
    rng=np.random.default_rng(seed);draws=[]
    for _ in range(10):
        w=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),100).astype(float)
        numerator=(w@loss.reshape(len(ids),-1)).reshape(100,n_clocks,len(COMPARISONS))
        denominator=(w@counts)[:,:,None]
        if not np.all(denominator):raise ValueError("A bootstrap sample lost a clock")
        draws.append((numerator/denominator).mean(1))
    return np.concatenate(draws)


def evaluate(panel,models,clocks):
    groups={};scores=[];draws=[]
    for held in range(1,5):
        donor=[f for f in FIELDS if f.split("_")[1]!=str(held)]
        for field in FIELDS:
            if field.split("_")[1]!=str(held):continue
            visits=[]
            for h in clocks:
                k=f"{field}_{h}_";x=panel[k+"features"];y=panel[k+"event"]
                p=predict_field(x,h,models,str(held));n,end,prev,visible,*_=panel[k+"totals"]
                donor_totals=np.stack([panel[f"{f}_{h}_totals"] for f in donor]);dn,de,_,dv,*_=donor_totals.T
                div=density_estimate(density_parameters(dn,dv,False),n,False)
                field_density=density_estimate(density_parameters(dn,de,True),n,True)
                expected={m:float(p[m].sum()) for m in ("tracking","history",*ADJUSTMENTS)}
                assert abs(expected["tracking"]-expected["tracking_anchor"])<1e-6
                well=groups.setdefault((str(held),h),[])
                well.append(dict(field=field,n=int(n),end=int(end),prev=int(prev),visible=int(visible),
                                 donor_totals=donor_totals,donor_divisions=div,field_density=field_density,expected=expected))
                age=x[:,1]
                for subset,mask in (("all",np.ones(len(x),bool)),("former_excluded",~((age>=6)&(age<=30)&np.isfinite(x[:,4])&np.isfinite(x[:,5]))),
                                    ("unknown_age",age<0),("confirmed_followup",panel[k+"resolved"])):
                    for method in (*COMPARISONS,*ADJUSTMENTS):
                        if mask.any():
                            scores.append(dict(field=field,clock=h,subset=subset,method=method,**measure(y[mask],p[method][mask])))
                base=(y-p["tracking_anchor"])**2
                differences=np.column_stack([(y-p[m])**2-base for m in COMPARISONS])
                visits.append((x[:,0],differences))
            draws.append(bootstrap(visits,1000+int(held)*10+int(field.rsplit("_",1)[1])))
    wells={}
    for (held,h),items in groups.items():
        d=items[0]["donor_totals"].reshape(3,2,-1)
        references=[(dv[:,2],dv[:,0],dv[:,1]) for dv in d]
        receiving=[r["prev"] for r in items],[r["n"] for r in items]
        earlier=count_forecast(*receiving,references)
        variants={m:float(earlier[m]) for m in ("density","plain_peers","half_recent_residual","recent_linear","density_linear_mean")}
        for method in items[0]["expected"]:
            variants["density_"+method]=sum(max(0.,r["field_density"]+r["expected"][method]-r["donor_divisions"]) for r in items)
        variants["mean_residual_and_tracking"]=.5*(earlier["half_recent_residual"]+variants["density_tracking"])
        wells[held+"|"+str(h)]=dict(truth=sum(r["end"] for r in items),predictions=variants)
    summaries={}
    for subset in set(r["subset"] for r in scores):
        summaries[subset]={}
        for method in (*COMPARISONS,*ADJUSTMENTS):
            selected=[r for r in scores if r["subset"]==subset and r["method"]==method]
            summaries[subset][method]={k:float(np.mean([r[k] for r in selected if r[k] is not None])) for k in ("brier","auc","predicted")}
    counts={m:{"mae":float(np.mean([abs(r["predictions"][m]-r["truth"]) for r in wells.values()])),
               "log2_mae":float(np.mean([abs(np.log2((r["predictions"][m]+.5)/(r["truth"]+.5))) for r in wells.values()]))}
            for m in next(iter(wells.values()))["predictions"]}
    confidence=np.quantile(np.mean(draws,axis=0),[.025,.975],axis=0)
    return dict(summary=summaries,count_scores=counts,wells=wells,strata=scores,
                paired_brier_improvement_over={k:v.tolist() for k,v in zip(COMPARISONS,confidence.T)},
                landmarks=sum(r["n"] for r in scores if r["method"]=="history" and r["subset"]=="all"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);sub=cli.add_subparsers(dest="mode",required=True)
    score=sub.add_parser("score");score.add_argument("panel",type=Path);score.add_argument("frozen",type=Path);score.add_argument("output",type=Path)
    predict=sub.add_parser("predict");predict.add_argument("tracks",type=Path);predict.add_argument("--fold",choices=("1","2","3","4","external"),required=True)
    predict.add_argument("--frozen",type=Path,default=Path(__file__).resolve().parents[1]/"results/min_visible_frozen.json.gz")
    a=cli.parse_args();models=load(a.frozen)
    if a.mode=="predict":print(json.dumps(public_forecast(json.loads(a.tracks.read_text()),models,a.fold),indent=2))
    else:
        with np.load(a.panel) as packed:
            panel={k:packed[k] for k in packed.files}
        save(a.output,{name:evaluate(panel,models,clocks) for name,clocks in (("new",CALIBRATION),("previous",TEST))})

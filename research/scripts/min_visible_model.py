"""Forecast a witnessed division within six hours for any currently visible Min track."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from lineage_clock import load,save
from min_visible_source import FIELDS,TRAIN,TEST
from rb_lineage_division import coefficients

RIDGE=("age","tracking","availability","level","history")
EMPIRICAL=("binned_tracking","binned_history")


def basis(value,knots,scale):
    return np.column_stack([value/scale,*[np.maximum(value-k,0)/scale for k in knots]])


def design(features,hour,mode):
    if mode not in RIDGE:raise ValueError("Unknown design")
    _,age,observed,segment,current,prior=features.T
    known=(age>=0).astype(float)
    clock=np.asarray(hour,dtype=float)
    positive=np.clip(age,0,40)
    age_terms=basis(positive,(3,6,12,18,24,30),6)
    parts=[np.ones(len(age)),known,age_terms,basis(clock,(12,24,36),12)]
    if mode=="age":return np.column_stack(parts)
    duration=basis(np.minimum(observed,40),(1,3,6,12,24),6)
    parts.extend([duration,duration*known[:,None],basis(np.minimum(segment,6),(1,3),3),segment<observed])
    if mode=="tracking":return np.column_stack(parts)
    availability=np.column_stack([np.isfinite(current),np.isfinite(prior)]).astype(float)
    parts.extend([availability,availability*known[:,None]])
    if mode=="availability":return np.column_stack(parts)
    level=np.clip(np.nan_to_num(current,nan=1.),0,2.5)
    marker=basis(level,(.5,1.2,1.8),1)*availability[:,0,None]
    parts.extend([marker,marker*known[:,None],marker*np.minimum(positive,24)[:,None]/12,
                  marker*np.minimum(observed,12)[:,None]/6])
    if mode=="history":
        delta=(level-np.clip(np.nan_to_num(prior,nan=1.),0,2.5))*availability.prod(1)
        change=np.column_stack([delta,abs(delta),delta*(level-1.)])
        parts.extend([change,change*known[:,None],change*np.minimum(observed,12)[:,None]/6])
    return np.column_stack(parts)


def bins(features,clock):
    _,age,observed,segment,current,prior=features.T
    known=age>=0
    duration=np.where(known,age,observed)
    # Integer codes are nested. Missing readings occupy their own level.
    phase=((np.digitize(clock,[12,24,36])*2+known)*9+np.digitize(duration,[.4,1,3,6,9,12,18,24]))
    track=phase*2+(segment+1e-8<observed)
    level=track*10+np.where(np.isfinite(current),1+np.digitize(current,[.3,.5,.8,1.2,1.5,1.8,2.2]),0)
    delta=current-prior
    history=level*7+np.where(np.isfinite(delta),1+np.digitize(delta,[-.3,-.1,.1,.3]),0)
    return (np.digitize(clock,[12,24,36]),phase,track,level,history)


def empirical_fit(features,hour,y,weights):
    out=[]
    for index in bins(features,hour):
        size=np.bincount(index,weights=weights)
        yes=np.bincount(index,weights=weights*y)
        out.append({str(k):[float(size[k]),float(yes[k])] for k in np.flatnonzero(size)})
    return {"prior":float(np.average(y,weights=weights)),"bins":out}


def probabilities(features,hour,model):
    clocks=np.full(len(features),hour)
    out={m:expit(design(features,clocks,m)@coef) for m,coef in model["ridge"].items()}
    p=np.full(len(features),model["empirical"]["prior"])
    for depth,(table,index) in enumerate(zip(model["empirical"]["bins"],bins(features,clocks))):
        for value in np.unique(index):
            n,yes=table.get(str(value),(0.,0.))
            keep=index==value
            p[keep]=(yes+32*p[keep])/(n+32)
        if depth==2:out["binned_tracking"]=p.copy()
    out["binned_history"]=p
    return out


def density_parameters(count,observed,fold):
    x=np.log2(count+.5)
    y=np.log2((observed+.5)/(count+.5)) if fold else observed/count
    centered=x-x.mean()
    return [float(x.mean()),float(y.mean()),float((centered*(y-y.mean())).mean()/((centered**2).mean()+.25**2))]


def density_estimate(params,count,fold):
    x,intercept,slope=params
    estimate=intercept+slope*(np.log2(count+.5)-x)
    return float(max(0,(count+.5)*2**estimate-.5) if fold else count*np.clip(estimate,0,1))


def fit_other_wells(panel,donors):
    arrays=[];clocks=[];labels=[];weights=[]
    for field in donors:
        for h in TRAIN:
            key=f"{field}_{h}_"
            x=panel[key+"features"]
            arrays.append(x);clocks.extend([h]*len(x));labels.extend(panel[key+"event"])
            weights.extend([1/len(x)]*len(x))
    x=np.concatenate(arrays);hour=np.array(clocks);y=np.array(labels,float)
    weight=np.array(weights);weight/=weight.mean()
    fits={m:coefficients(design(x,hour,m),y,weight,False) for m in RIDGE}
    metadata={}
    for h in TRAIN+TEST:
        totals=np.array([panel[f"{f}_{h}_totals"] for f in donors])
        n,end,_,visible,later,start,stop=totals.T
        grouped=totals.reshape(3,2,-1).sum(1)
        pooled=grouped.T
        metadata[str(h)]=dict(rate=float(np.mean(pooled[3]/pooled[0])),
                   future_rate=float(np.mean((pooled[4]+pooled[5]-pooled[6])/pooled[0])),
                   log_peer=float(np.mean(np.log2((pooled[1]+1)/(pooled[0]+1)))),
                   density=density_parameters(n,end,True),divisions=density_parameters(n,visible,False))
    return {"ridge":fits,"empirical":empirical_fit(x,hour,y,weight),"donors":list(donors),"by_clock":metadata,
            "training_decisions":len(x)}


def freeze(panel):
    return {str(held):fit_other_wells(panel,[f for f in FIELDS if f.split("_")[1]!=str(held)]) for held in range(1,5)}


def measure(y,p):
    count=int(y.sum());ranks=rankdata(p)
    auc=None if count in (0,len(y)) else float((ranks[y].sum()-count*(count+1)/2)/(count*(len(y)-count)))
    return dict(n=len(y),events=count,brier=float(np.mean((p-y)**2)),auc=auc,predicted=float(np.mean(p)))


def summarize(rows):
    return {k:float(np.mean(v)) if v else None for k in ("brier","auc","predicted")
            if (v:=[r[k] for r in rows if r[k] is not None]) or k=="auc"}


def score(panel,models):
    out={}
    for name,clocks in (("primary",TEST),("original",TRAIN)):
        individual=defaultdict(list);counts=defaultdict(list);strata=[]
        coverage=defaultdict(int)
        for field in FIELDS:
            well=field.split("_")[1];model=models[well]
            if field in model["donors"] or len(model["donors"])!=6:raise ValueError("Invalid holdout")
            for h in clocks:
                key=f"{field}_{h}_";x=panel[key+"features"];y=panel[key+"event"];resolved=panel[key+"resolved"]
                n,end,previous,visible,later,starts,ends=map(int,panel[key+"totals"])
                meta=model["by_clock"][str(h)];ps=probabilities(x,h,model)
                ps["donor_rate"]=np.full(n,meta["rate"])
                age=x[:,1];both=np.isfinite(x[:,4])&np.isfinite(x[:,5])
                prior=(age>=6)&(age<=30)&both
                masks={"all":np.ones(n,bool),"formerly_excluded":~prior,"previously_eligible":prior,
                       "unknown_age":age<0,"young":(age>=0)&(age<6),"older":age>30,
                       "resolved":resolved,"current_available":np.isfinite(x[:,4]),"history_available":both}
                for subset,mask in masks.items():
                    coverage[subset]+=int(mask.sum());coverage[subset+"_events"]+=int(y[mask].sum())
                    if not mask.any():continue
                    for method,p in ps.items():
                        metric=measure(y[mask],p[mask]);individual[(subset,method)].append(metric)
                        if subset in ("all","formerly_excluded","unknown_age"):
                            strata.append(dict(field=field,hour=h,subset=subset,method=method,**metric))
                expected={m:float(p.sum()) for m,p in ps.items()}
                nuisance=n*meta["future_rate"]
                density=density_estimate(meta["density"],n,True)
                div_ref=density_estimate(meta["divisions"],n,False)
                forecasts={"density":density,"matched":(n+.5)*2**meta["log_peer"]-.5,"recent_linear":max(0,2*n-previous),
                           "oracle":max(0,n+visible+nuisance),"density_oracle":max(0,density+visible-div_ref)}
                for m,e in expected.items():
                    forecasts["coupled_"+m]=max(0,n+e+nuisance)
                    forecasts["density_"+m]=max(0,density+e-div_ref)
                counts[(well,h)].append(dict(visible=visible,truth=end,N=n,later=later,net_flow=starts-ends,
                                             expected=expected,forecast=forecasts))
        wells={}
        for (w,h),rows in counts.items():
            if len(rows)!=2:raise ValueError("Missing field")
            agg={k:sum(r[k] for r in rows) for k in ("N","truth","visible","later","net_flow")}
            for key in ("forecast","expected"):
                agg[key]={m:sum(r[key][m] for r in rows) for m in rows[0][key]}
            wells[f"{w}|{h}"]=agg
        count_scores={m:{"mae":float(np.mean([abs(r["forecast"][m]-r["truth"]) for r in wells.values()])),
                        "log2_mae":float(np.mean([abs(np.log2((r["forecast"][m]+.5)/(r["truth"]+.5))) for r in wells.values()]))}
                      for m in next(iter(wells.values()))["forecast"]}
        split_scores={m:float(np.mean([abs(r["expected"][m]-r["visible"]) for r in wells.values()]))
                      for m in next(iter(wells.values()))["expected"]}
        out[name]=dict(coverage=dict(coverage),bin_scores={s:{m:summarize(individual[s,m]) for m in ps}
                       for s in masks if any(individual[s,m] for m in ps)},count_scores=count_scores,
                       split_mae=split_scores,wells=wells,strata=strata)
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="stage",required=True)
    f=sub.add_parser("freeze");f.add_argument("panel",type=Path);f.add_argument("output",type=Path)
    s=sub.add_parser("score");s.add_argument("panel",type=Path);s.add_argument("frozen",type=Path);s.add_argument("output",type=Path)
    a=cli.parse_args()
    with np.load(a.panel) as packed:
        panel={k:packed[k] for k in packed.files}
    if a.stage=="freeze":save(a.output,freeze(panel))
    else:save(a.output,score(panel,load(a.frozen)))

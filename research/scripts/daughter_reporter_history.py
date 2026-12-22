"""Train and evaluate six-hour daughter division forecasts from paired reporter histories."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.spatial import cKDTree

from daughter_reporter_source import ARMS, TRAIN_HOURS, INTERMEDIATE, LATE
from lineage_clock import load, save
from rb_cdk2_comparators import ridge_matrix
from rb_cdk2_cross_lab import interpolate
from rb_cdk2_paired import concordance
from rb_independent_division import digest
from rb_inheritance_transfer import equal_weights, metrics
from rb_lineage_division import coefficients

SINGLE=("age","level","velocity")
PAIRED=("paired","paired_velocity","lagged_phase_velocity")


def eligible(rows,paired):
    keys=("cdk2","prior_cdk2","apc","prior_apc","lag_apc","lag_prior_apc") if paired else ("cdk2","prior_cdk2")
    return [r for r in rows if all(r[k] is not None and np.isfinite(r[k]) for k in keys)]


def clock_basis(hours):
    # Linear interpolation between learned visits, flat beyond the last one.
    time=np.minimum(np.asarray(hours,float),18.)
    return np.maximum(0.,1.-abs(time[:,None]-np.array(TRAIN_HOURS[1:]))/6.)


def design(rows,method,timed,both_classes):
    if method not in SINGLE+PAIRED: raise ValueError("Unknown reporter method")
    age=np.array([r["age"] for r in rows])
    c=np.clip([r["cdk2"] for r in rows],0,2.5)
    spline=np.column_stack([c,np.maximum(0,c-.5),np.maximum(0,c-1.2)])
    columns=[ridge_matrix(rows,method!="age",False,False)]
    clocks=clock_basis([r["hour"] for r in rows])
    if timed:
        columns.append(clocks)
        if both_classes:
            active=np.array([r["active"] for r in rows])
            columns.extend([active,clocks*active[:,None]])
        if method!="age":
            columns.extend(spline*col[:,None] for col in clocks.T)
    if method in ("age","level"):
        return np.column_stack(columns)
    features=[]
    if method in ("velocity","paired_velocity","lagged_phase_velocity"):
        delta=c-np.clip([r["prior_cdk2"] for r in rows],0,2.5)
        features.extend([delta,abs(delta),delta*(c-1.2)])
    if method in PAIRED:
        prefix="lag_" if method=="lagged_phase_velocity" else ""
        # The activity is bounded and often close to zero. A log transform
        # preserves resolution there, with no fitted receiving scale.
        phase=np.log1p(100*np.clip([r[prefix+"apc"] for r in rows],0,1))/np.log(101.)
        features.extend([phase,phase*(c-1.2),np.maximum(0,phase-.5)])
        if method!="paired":
            previous=np.log1p(100*np.clip([r[prefix+"prior_apc"] for r in rows],0,1))/np.log(101.)
            features.append(phase-previous)
    extra=np.column_stack(features)
    columns.extend([extra,extra*((age-15)/12)[:,None]])
    if timed:
        columns.extend(extra*col[:,None] for col in clocks.T)
    return np.column_stack(columns)


def fit(rows,methods,timed):
    groups={r["active"] for r in rows}
    y=np.array([r["y"] for r in rows],float)
    weight=equal_weights(rows)
    both=len(groups)>1
    return {"timed":timed,"both":both,"rows":len(rows),
            "beta":{k:coefficients(design(rows,k,timed,both),y,weight,False) for k in methods}}


def probabilities(rows,model):
    return {k:expit(design(rows,k,model["timed"],model["both"])@value) for k,value in model["beta"].items()}


def coordinates(rows,method,timed):
    c=np.clip([r["cdk2"] for r in rows],0,2.5)
    cols=[np.array([r["age"] for r in rows])/3]
    if method!="age":
        cols.append(c/.2)
    if timed:
        cols.extend([np.array([r["hour"] for r in rows])/4,np.array([r["active"] for r in rows])*2.])
    if method in ("velocity","paired_velocity","lagged_phase_velocity"):
        cols.append((c-np.clip([r["prior_cdk2"] for r in rows],0,2.5))/.2)
    if method in PAIRED:
        prefix="lag_" if method=="lagged_phase_velocity" else ""
        phase=np.log1p(100*np.clip([r[prefix+"apc"] for r in rows],0,1))/np.log(101.)
        cols.append(phase/.2)
        if method!="paired":
            earlier=np.log1p(100*np.clip([r[prefix+"prior_apc"] for r in rows],0,1))/np.log(101.)
            cols.append((phase-earlier)/.2)
    return np.column_stack(cols)


def neighbor_weights(donors,receivers,method,timed):
    tree=cKDTree(coordinates(donors,method,timed))
    distance,index=tree.query(coordinates(receivers,method,timed),k=min(128,len(donors)))
    if len(donors)==1:
        distance,index=distance[:,None],index[:,None]
    weights=equal_weights(donors)
    local=weights[index]*np.exp(-.5*(distance/np.maximum(distance[:,-1:],1e-9))**2)
    return index,local,weights


def neighbors(donors,receivers,method,timed):
    """A local event frequency from the 128 nearest observations in the same measurements."""
    index,w,weights=neighbor_weights(donors,receivers,method,timed)
    y=np.array([r["y"] for r in donors],float)
    prior=np.average(y,weights=weights)
    return (np.sum(w*y[index],axis=1)+2*prior)/(w.sum(1)+2)


def training(arms,held):
    return [r for arm,group in arms.items() if arm!=held for r in eligible(group,True) if r["hour"] in TRAIN_HOURS]


def freeze(minimum,cornwell):
    arms=load(cornwell)["groups"]
    minrows=[r for g in load(minimum)["groups"].values() for r in eligible(g,False)]
    vehicle=[r for r in eligible(arms["DMSO"],False) if r["hour"] in TRAIN_HOURS]
    return {"min":fit(minrows,SINGLE,False),"vehicle":fit(vehicle,SINGLE,False),
            "arms":{arm:fit(training(arms,arm),SINGLE+PAIRED,True) for arm in arms},
            "source_sha256":{"min":digest(minimum),"cornwell":digest(cornwell)}}


def archived_baseline(rows,release,arm):
    spec=release["arms"][arm]
    if arm!="DMSO":
        return expit(design(rows,"level",True,spec["ridge"]["both_treatment_classes"])@spec["ridge"]["coefficients"])
    # Evaluate the original table at the present age and value on each
    # bracketing time, then interpolate probabilities in treatment time.
    age_index=np.rint((np.array([r["age"] for r in rows])-6)*5).astype(int)
    state_index=np.rint(np.clip([r["cdk2"] for r in rows],0,2.5)*40).astype(int)
    time=np.clip([r["hour"] for r in rows],0,18)
    levels=np.array([np.asarray(spec["kernel"][str(h)])[age_index,state_index] for h in TRAIN_HOURS])
    weights=np.maximum(0.,1.-abs(time[None,:]-np.array(TRAIN_HOURS)[:,None])/6.)
    return np.sum(weights*levels,axis=0)


def summarize(rows,predictions,strata):
    y=np.array([r["y"] for r in rows],bool)
    fields=np.asarray(strata)
    output={}
    for name,mask in (("all",np.ones(len(rows),bool)),("resolved",np.array([r["resolved"] for r in rows],bool))):
        slices={}
        for s in np.unique(fields):
            take=mask&(fields==s)
            if take.any():
                slices[str(s)]={"n":int(take.sum()),"events":int(y[take].sum()),
                                "methods":{m:metrics(y[take],p[take]) for m,p in predictions.items()}}
        means={}
        for m in predictions:
            means[m]={}
            for measure in ("brier","auc"):
                values=[v["methods"][m][measure] for v in slices.values() if v["methods"][m][measure] is not None]
                means[m][measure]=float(np.mean(values)) if values else None
        output[name]={"mean":means,"strata":slices}
    return output


def paired_gain(rows,one,two,y,hours):
    ids,ix=np.unique([r["id"] for r in rows],return_inverse=True)
    times,t=np.unique(hours,return_inverse=True)
    sums=np.zeros((len(ids),len(times)));counts=np.zeros_like(sums)
    np.add.at(sums,(ix,t),(one-y)**2-(two-y)**2)
    np.add.at(counts,(ix,t),1)
    rng=np.random.default_rng(27831)
    gains=[]
    for _ in range(20):
        pick=rng.integers(len(ids),size=(50,len(ids)))
        gains.extend((sums[pick].sum(1)/counts[pick].sum(1)).mean(axis=1))
    return np.quantile(gains,[.025,.975]).tolist()


def score(minimum,cornwell,models,results):
    if models["source_sha256"]!={"min":digest(minimum),"cornwell":digest(cornwell)}:
        raise ValueError("Input files differ from the frozen analysis")
    arms=load(cornwell)["groups"]; minset=load(minimum)["groups"]
    release=load(results/"rb_cdk2_comparators_model.json.gz")
    external=load(results/"rb_cdk2_cross_lab_frozen.json.gz")["coefficients"]
    output={}
    for arm,allrows in arms.items():
        rows=eligible(allrows,True);train=training(arms,arm)
        pred=probabilities(rows,models["arms"][arm])
        pred["deployed_level"]=archived_baseline(rows,release,arm)
        pred.update({"Min_"+k:v for k,v in probabilities(rows,models["min"]).items()})
        pred["Min_archived_level"]=interpolate(np.array([r["age"] for r in rows]),np.array([r["cdk2"] for r in rows]),external)["age_interaction"]
        for method in ("level","velocity","paired","paired_velocity","lagged_phase_velocity"):
            pred["neighbors_"+method]=neighbors(train,rows,method,True)
        hour=np.array([r["hour"] for r in rows])
        groups={}
        for key,times in (("original",TRAIN_HOURS),("intermediate",INTERMEDIATE),("extrapolation",LATE)):
            selected=np.isin(hour,times)
            rs=[r for r,keep in zip(rows,selected) if keep]
            by_method={k:p[selected] for k,p in pred.items()}
            groups[key]=summarize(rs,by_method,hour[selected])
            groups[key]["eligible"]=sum(r["hour"] in times for r in allrows)
            groups[key]["included"]=len(rs)
            if key=="intermediate":
                y=np.array([r["y"] for r in rs],bool)
                groups[key]["paired_gain_95"]={k:paired_gain(rs,by_method["deployed_level"],by_method[k],y,hour[selected])
                                               for k in ("velocity","paired_velocity","lagged_phase_velocity")}
                groups[key]["neighbor_gain_95"]={base:paired_gain(rs,by_method[base],by_method["neighbors_paired_velocity"],y,hour[selected])
                                                for base in ("deployed_level","neighbors_velocity","neighbors_paired")}
                groups[key]["same_age_time"]={k:concordance(rs,y,by_method[k]) for k in ("level","velocity","paired_velocity")}
        output[arm]=groups
    rows=[r for group in minset.values() for r in eligible(group,False)]
    pred=probabilities(rows,models["vehicle"])
    return {"arms":output,"reverse_vehicle_to_min":summarize(rows,pred,[r["field"] for r in rows]),
            "source_sha256":models["source_sha256"]}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="stage",required=True)
    for name,keys in (("freeze",("min","cornwell","output")),("score",("min","cornwell","models","results","output"))):
        cmd=sub.add_parser(name)
        for key in keys: cmd.add_argument(key,type=Path)
        if name=="score":cmd.add_argument("--sha256",required=True)
    a=cli.parse_args()
    if a.stage=="freeze":
        answer=freeze(a.min,a.cornwell)
    else:
        if digest(a.models)!=a.sha256:cli.error("Frozen fit checksum mismatch")
        answer=score(a.min,a.cornwell,load(a.models),a.results)
        answer["fit_sha256"]=a.sha256
    save(a.output,answer)

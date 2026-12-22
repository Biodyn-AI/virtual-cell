"""Forecast documented G2 exit using CDK2 history from held interventions."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit

from cdk2_exit_source import PRIMARY, PULSE_HOURS, PULSES, REPEAT, TRAIN_HOURS
from daughter_competing_hazards import predict as old_regression
from daughter_fates import joint
from daughter_ordered_forecast import ordered
from daughter_reporter_history import clock_basis
from lineage_clock import load, save
from rb_independent_division import digest
from rb_inheritance_transfer import equal_weights, metrics
from rb_lineage_division import coefficients

MODELS=("clock","level","two_windows","history")


def design(rows,model,task,mixed=False):
    current=np.clip([r["cdk2"] for r in rows],0,2.5)
    if task=="timed":
        hour=np.array([r["hour"] for r in rows])
        age=np.array([r["age"] for r in rows])
        context=[(age-15)/8,np.maximum(age-15,0)/8,clock_basis(hour)]
        if mixed:
            context.append(np.array([r["active"] for r in rows],float))
        modifier=hour/12
    else:
        duration=np.array([r["duration"] for r in rows])
        context=[duration/4,np.maximum(duration-2,0)/4]
        modifier=duration/4
    columns=[np.ones(len(rows)),*context]
    if model!="clock":
        molecular=[current,np.maximum(current-.7,0),np.maximum(current-1.2,0)]
        if model in ("two_windows","history"):
            change=current-np.clip([r["prior_cdk2"] for r in rows],0,2.5)
            molecular.extend([change,np.maximum(0,-change)])
        if model=="history":
            molecular.extend([np.clip([r["peak"] for r in rows],0,2.5),np.clip([r["drop"] for r in rows],0,2.5),
                              [r["high_fraction"] for r in rows],[r["high_run"]/8 for r in rows],
                              [r["falling"] for r in rows],[r["coverage"] for r in rows]])
        signal=np.column_stack(molecular)
        columns.extend([signal,signal*modifier[:,None]])
    return np.column_stack(columns)


def coordinates(rows,task):
    if task=="timed":
        context=[[r["hour"]/4,r["age"]/4,2*float(r["active"])] for r in rows]
    else:
        context=[[r["duration"]/2] for r in rows]
    return np.column_stack([context,[[r["cdk2"]/.35,r["prior_cdk2"]/.35,r["drop"]/.4,
                            r["high_fraction"]/.4,r["high_run"]/3,r["falling"]/.35] for r in rows]])


def fit(rows,task):
    y=np.array([r["exit"] for r in rows],float)
    mixed=task=="timed" and len({r["active"] for r in rows})>1
    weight=equal_weights(rows)
    beta={m:coefficients(design(rows,m,task,mixed),y,weight,False) for m in MODELS}
    return dict(task=task,mixed=mixed,beta=beta,donor_rows=len(rows),donor_events=int(y.sum()))


def estimate(rows,fitted):
    return {m:expit(design(rows,m,fitted["task"],fitted["mixed"])@b) for m,b in fitted["beta"].items()}


def neighbor(donors,rows,task):
    coords=coordinates(donors,task)
    y=np.array([r["exit"] for r in donors])
    weights=equal_weights(donors)
    distance,index=cKDTree(coords).query(coordinates(rows,task),k=min(128,len(donors)))
    weight=np.exp(-.5*(distance/np.maximum(1e-8,distance[:,[-1]]))**2)*weights[index]
    return ((weight*y[index]).sum(1)+2*np.average(y,weights=weights))/(weight.sum(1)+2)


def donors_for(groups,arm,task,hour=None):
    return [r for k,rs in groups.items() if k!=arm for r in rs
            if (r["hour"] in TRAIN_HOURS if task=="timed" else r["hour"]==hour)]


def prevalence(donor,rows,task):
    covariate="hour" if task=="timed" else "duration"
    knots=TRAIN_HOURS if task=="timed" else PULSES
    curve=[]
    for x in knots:
        subsets={}
        for r in donor:
            if r[covariate]==x:
                subsets.setdefault(r["arm"],[]).append(r["exit"])
        curve.append(np.mean([np.mean(group) for group in subsets.values()]))
    return np.interp([r[covariate] for r in rows],knots,curve)


def precision(y,p):
    if not np.any(y):
        return None
    order=np.argsort(-p,kind="stable")
    tp=np.cumsum(y[order])
    ends=np.r_[np.flatnonzero(np.diff(p[order])!=0),len(p)-1]
    return float((np.diff(np.r_[0,tp[ends]])*(tp[ends]/(ends+1))).sum()/tp[-1])


def measure(y,p):
    m=metrics(y,p)
    m.update(average_precision=precision(y,p),event_rate=float(y.mean()),n=len(y))
    return m


def summary(rows,pred,by):
    clocks=np.array([r[by] for r in rows])
    y=np.array([r["exit"] for r in rows],bool)
    return {name:{str(clock):measure(y[clocks==clock],prob[clocks==clock]) for clock in sorted(set(clocks))}
            for name,prob in pred.items()}


def boot(rows,pred,by,seed):
    # Whole-cell resampling retains the pairing between methods and decisions.
    # Each clock or pulse has equal weight after resampling the cells.
    y=np.array([r["exit"] for r in rows])
    _,cells=np.unique([r["id"] for r in rows],return_inverse=True)
    _,group=np.unique([r[by] for r in rows],return_inverse=True)
    count=np.zeros((cells.max()+1,group.max()+1))
    np.add.at(count,(cells,group),1.)
    references=[k for k in ("donor_rate","two_windows","old_paired","history","neighbors") if k in pred]
    deltas=np.zeros((*count.shape,len(references)))
    for j,key in enumerate(references):
        gain=(pred[key]-y)**2-(pred["blend"]-y)**2
        np.add.at(deltas[:,:,j],(cells,group),gain)
    rng=np.random.default_rng(seed)
    batches=[]
    for _ in range(40):
        w=rng.multinomial(len(count),np.full(len(count),1/len(count)),size=50)
        den=(w@count)[:,:,None]
        num=(w@deltas.reshape(len(count),-1)).reshape(50,count.shape[1],-1)
        batches.append((num/den).mean(1))
    return {key:v for key,v in zip(references,np.vstack(batches).T)}


def freeze(source):
    return {"timed":{arm:fit(donors_for(source["timed"],arm,"timed"),"timed") for arm in source["timed"]},
            "pulses":{arm:{str(h):fit(donors_for(source["pulses"],arm,"pulse",h),"pulse") for h in PULSE_HOURS}
                        for arm in source["pulses"]},"sources":source["sources"]}


def forecasts(rows,donor,fitted):
    p=estimate(rows,fitted)
    p["donor_rate"]=prevalence(donor,rows,fitted["task"])
    p["neighbors"]=neighbor(donor,rows,fitted["task"])
    p["blend"]=(p["history"]+p["neighbors"])/2
    return p


def add_oracle(rows,p,by):
    vals=np.array([r[by] for r in rows])
    y=np.array([r["exit"] for r in rows])
    lookup={key:np.mean(y[vals==key]) for key in set(vals)}
    p["receiver_frequency"]=np.array([lookup[k] for k in vals])


def published(rows,donor_file,old,arm):
    donor=[r for a,rs in donor_file["donors"].items() if a!=arm for r in rs]
    results={}
    for key,method in (("old_cdk2","velocity"),("old_paired","paired_velocity")):
        direct,_=old_regression(rows,method,old["fits"][arm][method])
        results[key]=.5*(ordered(direct)[:,2,2]+joint(donor,rows,method)[:,2,2])
    return results


def intervals(draws):
    return {k:np.quantile(v,[.025,.975]).tolist() for k,v in draws.items()}


def score(source,fits,previous,old):
    output={"timed":{},"pulses":{},"sources":source["sources"]}
    for title,times in (("primary",PRIMARY),("repeat",REPEAT)):
        scores={}
        active_draws=[]
        for i,(arm,group) in enumerate(source["timed"].items()):
            rows=[r for r in group if r["hour"] in times]
            d=donors_for(source["timed"],arm,"timed")
            p=forecasts(rows,d,fits["timed"][arm])
            p.update(published(rows,previous,old,arm))
            add_oracle(rows,p,"hour")
            observed=np.array([r["resolved"] for r in rows])
            bootstraps=boot(rows,p,"hour",2711+i)
            scores[arm]=dict(all=summary(rows,p,"hour"),resolved=summary([r for r in rows if r["resolved"]],
                      {k:v[observed] for k,v in p.items()},"hour"),intervals=intervals(bootstraps),
                      cells=len({r["id"] for r in rows}),events=sum(r["exit"] for r in rows))
            if arm!="DMSO":
                active_draws.append(bootstraps)
        output["timed"][title]=dict(arms=scores,active_intervals=intervals(
            {k:np.mean([r[k] for r in active_draws],axis=0) for k in active_draws[0]}))
    for i,(arm,group) in enumerate(source["pulses"].items()):
        out={}
        for h in PULSE_HOURS:
            rows=[r for r in group if r["hour"]==h]
            donor=donors_for(source["pulses"],arm,"pulse",h)
            p=forecasts(rows,donor,fits["pulses"][arm][str(h)])
            add_oracle(rows,p,"duration")
            known={r["prefix"] for r in donor}
            unique=np.array([r["prefix"] not in known for r in rows])
            out[str(h)]=dict(all=summary(rows,p,"duration"),cells=len(rows),unique_prefixes=len({r["prefix"] for r in rows}),
                    matched_to_other_series=int((~unique).sum()),unmatched=summary([r for r,k in zip(rows,unique) if k],
                    {n:v[unique] for n,v in p.items()},"duration"),intervals=intervals(boot(rows,p,"duration",3019+i)))
        output["pulses"][arm]=out
    return output


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="stage",required=True)
    for name,keys in (("freeze",("source","output")),("score",("source","fit","donors","prior","output"))):
        cmd=sub.add_parser(name)
        for k in keys:cmd.add_argument(k,type=Path)
        if name=="score":cmd.add_argument("--sha256",required=True)
    a=cli.parse_args()
    data=load(a.source)
    if a.stage=="freeze":
        out=freeze(data)
        out["source_table_sha256"]=digest(a.source)
    else:
        if digest(a.fit)!=a.sha256:cli.error("The frozen exit models do not match")
        fitted=load(a.fit)
        prior=load(a.prior)
        if fitted["source_table_sha256"]!=digest(a.source) or prior["donor_sha256"]!=digest(a.donors):
            cli.error("Incompatible source tables or released donor freeze")
        out=score(data,fitted,load(a.donors),prior)
        out["fit_sha256"]=a.sha256
    save(a.output,out)

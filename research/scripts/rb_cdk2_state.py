"""Estimate six-hour division risk from the cell's witnessed age and measured CDK2."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import expit

from lineage_clock import load, save
from rb_cdk2_landmark import split_well
from rb_inheritance_transfer import design, equal_weights, metrics
from rb_lineage_division import AGES, coefficients


def matrices(age,known,level,rb):
    if not np.isin(age,AGES).all() or not np.isfinite(level).all():
        raise ValueError("Supply a supported landmark age and finite CDK2 activity")
    # The three slopes allow the reporter to saturate or change direction.
    level=np.clip(level,0,2.5)
    state=np.column_stack([level,np.maximum(0,level-.5),np.maximum(0,level-1.2)])
    age_band=np.column_stack([age==a for a in AGES[1:]])
    age_only=np.column_stack([np.ones(len(age)),age_band])
    base=np.column_stack([age_only,known])
    both=np.column_stack([base,state])
    interaction=np.column_stack([both,*[state*flag[:,None] for flag in age_band.T]])
    return {"age":age_only,"age_known":base,"state_only":np.column_stack([age_only[:,0],state]),
            "age_state":both,"age_state_RB":np.column_stack([both,rb]),"age_interaction":interaction,
            "age_interaction_RB":np.column_stack([interaction,rb])}


def evaluate(source,native):
    paths=sorted(source.glob("cellinfo_*.json.gz"))
    if len(paths)!=8:
        raise ValueError("Expected all eight imaging sites")
    rows=[r for p in paths for r in load(p)["rows"] if r["cdk2"] is not None]
    fields=np.array([r["field"] for r in rows]);y=np.array([r["split"] for r in rows],bool)
    age=np.array([r["age"] for r in rows]);known=np.array([r["mother_hours"] is not None for r in rows])
    cdk2=np.array([r["cdk2"] for r in rows])
    rb=design(rows,"RB_delayed",load(native))[:,-1]
    designs=matrices(age,known,cdk2,rb)
    def fit(name,train,weights):
        return coefficients(designs[name][train],y[train].astype(float),weights,name.endswith("_RB"))
    folds={}
    for held in ("1","2","3","4"):
        train,test=split_well(fields,held)
        weights=equal_weights([r for r,k in zip(rows,train) if k])
        predictions={k:expit(x@fit(k,train,weights)) for k,x in designs.items()}
        groups={}
        for group,eligible in (("all",test),("resolved",test&[r["resolved"] for r in rows]),
                               ("checked",test&[r["checked"] for r in rows])):
            groups[group]={}
            for site in np.unique(fields[eligible]):
                include=eligible&(fields==site)
                groups[group][site]={k:metrics(y[include],v[include]) for k,v in predictions.items()}
        folds[held]=groups
    means={}
    for group in ("all","resolved","checked"):
        sites=[v for f in folds.values() for v in f[group].values()]
        means[group]={name:{metric:float(np.mean([v[name][metric] for v in sites if v[name][metric] is not None]))
                            for metric in ("auc","brier")} for name in designs}
    # Save the common, fully trained age/reporter model for a future recording.
    full=np.ones(len(rows),bool)
    return {"folds":folds,"site_means":means,"forecast_coefficients":fit("age_interaction",full,equal_weights(rows)),
            "sites":list(sorted(set(fields))),"landmarks":len(rows),
            "source_hashes":{p.name:sha256(p.read_bytes()).hexdigest() for p in paths}}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="stage",required=True)
    score=sub.add_parser("score")
    for arg in ("source","native","output"):
        score.add_argument(arg,type=Path)
    predict=sub.add_parser("predict")
    predict.add_argument("fit",type=Path)
    predict.add_argument("--age",type=int,choices=AGES,required=True)
    predict.add_argument("--cdk2",type=float,required=True,help="Median CDK2 C/N over the last observed hour")
    predict.add_argument("--mother-observed",action="store_true",help="Both mitoses of the mother were recorded")
    a=cli.parse_args()
    if a.stage=="score":
        save(a.output,evaluate(a.source,a.native))
    else:
        x=matrices(np.array([a.age]),np.array([a.mother_observed]),np.array([a.cdk2]),np.zeros(1))
        print(float(expit(x["age_interaction"][0]@load(a.fit)["forecast_coefficients"])))

"""Score measured CDK2 and simulated inherited RB with both sites of each well held out."""
import argparse
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from scipy.special import expit

from lineage_clock import load, save
from rb_inheritance_transfer import design, equal_weights, metrics
from rb_lineage_division import coefficients


def well(field):
    matched=re.fullmatch(r"cellinfo_([1-4])_12_[12]",field)
    if not matched:
        raise ValueError(f"Unrecognized source site {field}")
    return matched.group(1)


def split_well(fields,held):
    receiver=np.array([well(field)==held for field in fields])
    return ~receiver,receiver


def scaled(values,train):
    # The same scale is used in training and the unseen physical well.
    midpoint=float(np.median(values[train]))
    width=float(np.diff(np.percentile(values[train],[25,75]))[0]) or float(np.std(values[train])) or 1.
    return (values-midpoint)/width,[midpoint,width]


def run(source,native):
    paths=sorted(source.glob("cellinfo_*.json.gz"))
    expected={f"cellinfo_{w}_12_{s}.json.gz" for w in range(1,5) for s in (1,2)}
    if {p.name for p in paths}!=expected:
        raise ValueError("Expected eight Min imaging sites")
    all_rows=[r for p in paths for r in load(p)["rows"]]
    rows=[r for r in all_rows if r["cdk2"] is not None and np.isfinite(r["cdk2"])]
    fields=np.array([r["field"] for r in rows])
    y=np.array([r["split"] for r in rows],bool)
    cdk2=np.array([r["cdk2"] for r in rows])
    curves=load(native)
    raw_rb=design(rows,"RB_delayed",curves)[:,-1]
    age=design(rows,"age",curves)
    base=design(rows,"age_known",curves)
    maternal=design(rows,"age_mother_interaction",curves)
    folds={}
    for held in ("1","2","3","4"):
        train,test=split_well(fields,held)
        weights=equal_weights([r for r,selected in zip(rows,train) if selected])
        reporter,reporter_scale=scaled(cdk2,train)
        inherited,inherited_scale=scaled(raw_rb,train)
        designs={"age":age,"age_known":base,"age_maternal_interaction":maternal,
                 "RB":np.column_stack((base,raw_rb)),"RB_scaled":np.column_stack((base,inherited)),
                 "CDK2_only":np.column_stack((base[:,0],reporter)),"age_CDK2":np.column_stack((base,reporter)),
                 "age_CDK2_RB":np.column_stack((base,reporter,inherited))}
        fits={};predictions={}
        for name,matrix in designs.items():
            fits[name]=coefficients(matrix[train],y[train].astype(float),weights,"RB" in name)
            predictions[name]=expit(matrix@fits[name])
        summaries={}
        for name,eligible in (("all",test),("author_checked",test&[r["checked"] for r in rows]),
                              ("resolved",test&[r["resolved"] for r in rows])):
            summaries[name]={}
            for site in np.unique(fields[eligible]):
                use=eligible&(fields==site)
                summaries[name][site]={"visits":int(sum(use)),"positive":int(sum(y[use])),
                                       "methods":{k:metrics(y[use],v[use]) for k,v in predictions.items()}}
        folds[held]={"train_sites":sorted(set(fields[train])),"fit":fits,"reporter_scale":reporter_scale,
                     "inherited_scale":inherited_scale,"scores":summaries}
    averages={}
    for group in ("all","author_checked","resolved"):
        sites=[site for fold in folds.values() for site in fold["scores"][group].values()]
        averages[group]={method:{metric:float(np.mean([site["methods"][method][metric] for site in sites
                                          if site["methods"][method][metric] is not None])) for metric in ("brier","auc")}
                         for method in sites[0]["methods"]}
    return {"all_landmarks":len(all_rows),"scored_landmarks":len(rows),"resolved":sum(r["resolved"] for r in rows),
            "daughter_cells":len({r["id"] for r in rows}),"checked_landmarks":sum(r["checked"] for r in rows),
            "source_sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in paths},
            "native_sha256":sha256(native.read_bytes()).hexdigest(),"folds":folds,"site_means":averages}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","native","output"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    save(args.output,run(args.source,args.native))

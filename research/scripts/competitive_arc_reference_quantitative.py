"""Choose a calibrated RNA-amplitude predictor using held-out training-target forecasts."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from competitive_arc_reference import digest, read_splits, upstream
from competitive_arc_reference_kolf import EXTERNAL_TARGETS, add_donors, calibrate, mean_available, measured, ranks
from competitive_arc_reference_pds import compare_ranks
from competitive_crispri import dump, load


RULES={f"{center}_{w:g}_{gain:g}":(center,w,gain)
       for center,w,gain in product(("mean","median"),(0.,.25,.5,1.),(.5,1.,2.))}
REFERENCE="mean_0_1"


def compare_errors(errors,reference):
    summary=compare_ranks(errors,reference)
    summary["wins"]=int(sum(errors[k]<reference[k] for k in errors))
    return summary


def choose(performance, reference):
    keep=[k for k,v in performance.items() if v["pds"]>=performance[reference]["pds"]-1e-12]
    return min(keep,key=lambda k:(performance[k]["mae"],-performance[k]["pds"],abs(performance[k]["gain"]-1),k))


def parts(raw,sources,targets,genes,truth,train,query):
    axis={t:j for j,t in enumerate(targets)};ii=[axis[t] for t in train]
    qi=[axis[t] for t in query]
    calibrated={k:calibrate(x,truth,ii,train,genes) for k,x in sources.items()}
    center=truth.mean(axis=0).astype(np.float32)
    direct=mean_available([x[qi] for x in calibrated.values()])
    direct=np.where(np.isfinite(direct),direct,center)
    frames={k:pd.DataFrame(x,index=targets,columns=genes) for k,x in calibrated.items()}
    frames["H1"]=pd.DataFrame(truth,index=train,columns=genes)
    liu=upstream(raw,"linear")
    embedding=liu.perturbation_embedding(frames,"H1",liu.K_PERT)
    bilinear=liu.linear_from_other_screens(frames,"H1",train,query,embedding).to_numpy(np.float32)
    return dict(mean=center,median=np.median(truth,axis=0).astype(np.float32),
                direct=direct,bilinear=np.where(np.isfinite(bilinear),bilinear,center))


def forecast(parts,rule,control):
    center,w,gain=RULES[rule]
    residual=(1-w)*(parts["bilinear"]-parts["mean"])+w*(parts["direct"]-parts["mean"])
    return np.maximum(parts[center]+gain*residual,-control).astype(np.float32)


def fit(raw,subsets,train_file,output,seal):
    reg=load(raw/"axis.json.gz");targets,genes=reg["targets"],reg["genes"];split=read_splits(raw)
    train=sorted(split["Training"]);y,sd=measured(train_file,"train",train,genes)
    with np.load(train_file) as a:
        gg={g:i for i,g in enumerate(a["genes"].tolist())}
        ctrl=a["mean"][a["groups"].tolist().index("non-targeting"),[gg[g] for g in genes]].astype(np.float32)
    sources=add_donors(raw,subsets,targets,genes)
    sources["nour"]=(sources["nour"]*sd).astype(np.float32)
    permutation=sorted(range(len(train)),key=lambda i:sha256(("arc-rna-quantitative-v1/"+train[i]).encode()).digest())
    oof={k:np.empty(y.shape,np.float32) for k in RULES}
    folds=[]
    for offset in range(5):
        held=sorted(permutation[offset::5]);keep=sorted(set(range(len(train)))-set(held))
        query=[train[i] for i in held];folds.append(query)
        p=parts(raw,sources,targets,genes,y[keep],[train[i] for i in keep],query)
        for key in RULES:oof[key][held]=forecast(p,key,ctrl)
    perf={k:dict(pds=float(ranks(y,v,train,genes).mean()),mae=float(np.abs(v-y).mean()),gain=RULES[k][2])
          for k,v in oof.items()}
    selected=choose(perf,REFERENCE)
    val=sorted(split["Validation"]);test=sorted(split["Test"]);ext=list(EXTERNAL_TARGETS)
    query=sorted(set(val+test+ext));final=parts(raw,sources,targets,genes,y,train,query)
    bank={"genes":np.array(genes),"selected":np.array(selected),"reference":np.array(REFERENCE)}
    full={k:forecast(final,r,ctrl) for k,r in (("selected",selected),("liu",REFERENCE))}
    full["training_median"]=np.broadcast_to(final["median"],full["selected"].shape)
    full["training_mean"]=np.broadcast_to(final["mean"],full["selected"].shape)
    full["zero"]=np.zeros_like(full["selected"])
    for name,keys in (("validation",val),("test",test),("external",ext)):
        bank[name+"_targets"]=np.array(keys);indices=[query.index(t) for t in keys]
        for k,v in full.items():bank[name+"_"+k]=v[indices].astype(np.float32)
    np.savez_compressed(output,**bank)
    dump(seal,dict(selected=selected,reference=REFERENCE,folds=folds,training_oof=perf,sha256=digest(output)))


def score(validation,test,bankfile,seal,out):
    locked=load(seal)
    if digest(bankfile)!=locked["sha256"]:raise ValueError("Changed quantitative forecast")
    outputs={}
    with np.load(bankfile) as bank:
        genes=bank["genes"].tolist()
        for group,path in (("validation",validation),("test",test)):
            targets=bank[group+"_targets"].tolist()
            y,_=measured(path,group,targets,genes)
            stats={}
            for name in ("selected","liu","training_median","training_mean","zero"):
                x=bank[group+"_"+name]
                r=ranks(y,x,targets,genes);e=np.abs(y-x).mean(axis=1)
                stats[name]=dict(mean_pds=float(r.mean()),mae=float(e.mean()),
                                ranks=dict(zip(targets,r)),errors=dict(zip(targets,e)))
            pairs={n:dict(ranks=compare_ranks(stats["selected"]["ranks"],v["ranks"]),
                          errors=compare_errors(stats["selected"]["errors"],v["errors"]))
                   for n,v in stats.items() if n!="selected"}
            outputs[group]=dict(scores=stats,paired=pairs)
    dump(out,dict(selected=locked["selected"],reference=locked["reference"],sha256=locked["sha256"],panels=outputs))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="stage",required=True)
    for name,args in (("fit",("raw","subsets","train_file","output","seal")),("score",("validation","test","bankfile","seal","out"))):
        p=sub.add_parser(name)
        for k in args:p.add_argument(k,type=Path)
    v=vars(parser.parse_args());stage=v.pop("stage");{"fit":fit,"score":score}[stage](**v)

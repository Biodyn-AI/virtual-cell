"""Replay the released Liu et al. weighted/linear methods on the original H1 target split."""
import argparse
import csv
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from competitive_crispri import DEV, dump, load
from competitive_crispri_genome import extract, metrics


SOURCE={"weighted":"028bff72df8327c076501c37b76b503b6a63c0bd4223989a4e933fff5c1d960b",
        "linear":"dffe36ca42352c241a700ca3f493a031546efeadc864af123d8fafb8df499b9a"}
CAL=("HepG2","Jurkat")


def read_splits(raw,sizes=(150,50,100)):
    split={};seen=set()
    for name,n in zip(("Training","Validation","Test"),sizes):
        with (raw/f"pert_counts_{name}.csv").open() as fp:
            genes=[r["target_gene"] for r in csv.DictReader(fp)]
        if len(genes)!=n or len(set(genes))!=n:raise ValueError(f"Unexpected {name} count or duplicates")
        if seen.intersection(genes):raise ValueError("Original target splits overlap")
        seen.update(genes);split[name]=genes
    return split


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def upstream(raw,key):
    p=raw/f"liu_{key}.py"
    if digest(p)!=SOURCE[key]:raise ValueError(f"Unexpected {key} upstream source")
    spec=importlib.util.spec_from_file_location("liu_"+key,p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def prepare(raw,library,project,stocks):
    frozen=load(project/"competitive_crispri_genome_frozen.json.gz")
    split=read_splits(raw);train=split["Training"]
    all_targets=frozen["targets"];genes=frozen["genes"]
    if set(all_targets)!=set(sum(split.values(),[])):
        raise ValueError("Official target labels differ from the harmonized H1 inventory")
    for source in (*DEV,*CAL):
        with np.load(stocks/(source+".npz")) as data:
            np.savez_compressed(raw/("effect_"+source+".npz"),effect=data["effect"])
    # Physically construct training data without reading other H1 rows.
    train_info=extract(library,"H1_2025",genes,train,True)
    np.savez_compressed(raw/"h1_train.npz",effect=train_info["effect"])
    dump(raw/"axis.json.gz",dict(targets=all_targets,genes=genes,primary=frozen["primary"],selected=frozen["selected"]))
    origin=stocks/("prediction_"+frozen["selected"]+".npy")
    if digest(origin)!=frozen["prediction_sha256"][frozen["selected"]]:
        raise ValueError("Project predictions differ from frozen manifest")
    np.savez_compressed(raw/"project_frozen.npz",effect=np.load(origin))


def prepare_scoring(raw,stocks):
    # This separate file first participates after every output profile is sealed.
    with np.load(stocks/"H1_held.npz") as observed:
        np.savez_compressed(raw/"h1_evaluation.npz",**{k:observed[k] for k in ("effect","cpm","count")})


def paired_summary(ours,rival):
    ref={r["target"]:r for r in rival};rng=np.random.default_rng(7151)
    draws=rng.integers(len(ours),size=(2000,len(ours)))
    out={}
    for key in ("mae","correlation"):
        d=np.array([r[key]-ref[r["target"]][key] for r in ours])
        out[key]=dict(difference=float(d.mean()),difference_ci=np.percentile(d[draws].mean(axis=1),[2.5,97.5]).tolist())
    return out


def freeze(raw,profiles,seal):
    registry=load(raw/"axis.json.gz");genes,targets=registry["genes"],registry["targets"]
    split=read_splits(raw);train,test=split["Training"],split["Test"]
    weighted=upstream(raw,"weighted");linear=upstream(raw,"linear")
    def frame(name,index):
        with np.load(raw/(name+".npz")) as archive:
            return pd.DataFrame(archive["effect"],index=index,columns=genes)
    sources={d:frame("effect_"+d,targets) for d in DEV}
    h1=frame("h1_train",train);conditioned=dict(sources,H1=h1)
    template=pd.DataFrame(columns=genes)
    hweights=weighted.screen_weights(h1,sources,())
    proxy=[weighted.screen_weights(frame("effect_"+s,targets),sources,()) for s in CAL]
    pweights={d:float(np.mean([w.get(d,0.) for w in proxy])) for d in DEV}
    total=sum(pweights.values());pweights={d:v/total for d,v in pweights.items() if v>0}
    all_zero={k:weighted.weighted_prediction(sources,template,targets,v)
              for k,v in (("equal_donor",{d:.25 for d in DEV}),("proxy_calibrated",pweights))}
    predicted={"weighted_150":weighted.weighted_prediction(sources,template,test,hweights),
               "linear_training_150":linear.linear_from_training(h1,train,test)}
    embedding=linear.perturbation_embedding(conditioned,"H1",linear.K_PERT)
    predicted["linear_other_150"]=linear.linear_from_other_screens(conditioned,"H1",train,test,embedding)
    matrices={k:np.nan_to_num(v.to_numpy(dtype=np.float32),nan=0.) for k,v in dict(all_zero,**predicted).items()}
    np.savez_compressed(profiles,**matrices)
    dump(seal,dict(sha256=digest(profiles),weights_H1_150=hweights,weights_donor_proxy=pweights,
                   weights_donor_proxy_parts=proxy,common_panel=len(genes),test_targets=test,targets=targets,
                   received_h1_training=len(train),source_sha256=SOURCE))


def score(raw,profiles,seal,out):
    frozen=load(seal)
    if frozen["sha256"]!=digest(profiles):raise ValueError("Sealed forecasts changed")
    reg=load(raw/"axis.json.gz");genes,targets=reg["genes"],reg["targets"]
    test=frozen["test_targets"];testid=[targets.index(g) for g in test]
    with np.load(raw/"h1_evaluation.npz") as ft, np.load(profiles) as fp, np.load(raw/"project_frozen.npz") as pm:
        truth={k:ft[k] for k in ft.files}
        values={k:fp[k] for k in fp.files}
        values["project"]=pm["effect"]
        summary={}
        for group,index in (("official_100",testid),("new_289",reg["primary"])):
            performance={}
            for method,yhat in values.items():
                if method.endswith("_150"):
                    if group!="official_100":continue
                    temp=np.full(truth["effect"].shape,np.nan,dtype=np.float32);temp[testid]=yhat
                    yhat=temp
                rows=metrics(truth,yhat,genes,targets,index)
                performance[method]=dict(rows=rows,n=len(rows),mean_mae=float(np.mean([r["mae"] for r in rows])),
                                         mean_correlation=float(np.mean([r["correlation"] for r in rows])))
            for method,v in performance.items():
                v["project_minus_method"]=paired_summary(performance["project"]["rows"],v["rows"])
            summary[group]=performance
    dump(out,dict(project_method=reg["selected"],scores=summary,profiles_sha256=frozen["sha256"]))


def compact(raw,profiles,seal,out):
    frozen=load(seal)
    if digest(profiles)!=frozen["sha256"]:raise ValueError("Full prediction archive differs from seal")
    genes=load(raw/"axis.json.gz")["genes"]
    with np.load(profiles) as saved:
        np.savez_compressed(out,profiles=saved["linear_other_150"],targets=np.array(frozen["test_targets"]),
                            genes=np.array(genes))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="cmd",required=True)
    for name,keys in (("prepare",("raw","library","project","stocks")),
                      ("prepare-scoring",("raw","stocks")),("freeze",("raw","profiles","seal")),
                      ("score",("raw","profiles","seal","out")),("compact",("raw","profiles","seal","out"))):
        p=sub.add_parser(name)
        for k in keys:p.add_argument(k,type=Path)
    a=vars(cli.parse_args());cmd=a.pop("cmd")
    {"prepare":prepare,"prepare-scoring":prepare_scoring,"freeze":freeze,"score":score,"compact":compact}[cmd](**a)

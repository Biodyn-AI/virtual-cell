"""Export the frozen H1 retrieval model and predict from named donor perturbation profiles."""
import argparse
from pathlib import Path

import numpy as np

from competitive_arc_reference import digest, read_splits
from competitive_arc_reference_kolf import add_donors, mean_available, measured
from competitive_arc_reference_tail import RULES, combine, control_mean, exclude_self, moments, signed_tail, source_moments
from competitive_crispri import load


def predict(model,profiles,targets):
    genes=model["genes"].tolist();sources=model["sources"].tolist()
    if not set(profiles).intersection(sources):
        raise ValueError("At least one compatible donor profile is required")
    shape=(len(targets),len(genes))
    centered={}
    for name in sources:
        if name not in profiles:
            centered[name]=np.full(shape,np.nan,dtype=np.float32);continue
        x=profiles[name]
        if x.shape!=shape or np.isinf(x).any():
            raise ValueError("Donor rows must be target-by-gene arrays with NaN for unmeasured entries")
        residual=((x-model[name+"_mu"])/model[name+"_scale"]).astype(np.float32)
        residual[:,~model[name+"_known"]]=np.nan
        centered[name]=residual
    measured=np.stack([np.isfinite(x).any(axis=1) for x in centered.values()]).any(axis=0)
    if not measured.all():
        missing=[t for t,ok in zip(targets,measured) if not ok]
        raise ValueError(f"No supported donor response for {missing}")
    other=mean_available([x for n,x in centered.items() if n!="nour"])
    signal=combine(centered["nour"],other,float(model["weight"]))
    direction=np.tanh(signed_tail(signal,targets,genes,1.))
    delta=(model["center"]+float(model["gain"])*model["radius"]*direction).astype(np.float32)
    return dict(delta=delta,nonnegative_mean=np.maximum(0.,delta+model["control"]),
                control=model["control"],genes=np.array(genes),targets=np.array(targets))


def export(raw,subsets,train_file,lockfile,bankfile,model_path,render):
    frozen=load(lockfile)
    if digest(bankfile)!=frozen["sha256"]:raise ValueError("Changed original forecast bank")
    weight,reliability,tail,gain=RULES[frozen["selected"]]
    if reliability or tail!=1.:raise ValueError("Portable exporter supports the released dense unweighted model")
    reg=load(raw/"axis.json.gz");genes,targets=reg["genes"],reg["targets"]
    train=sorted(read_splits(raw)["Training"]);indices=[targets.index(t) for t in train];columns={g:i for i,g in enumerate(genes)}
    sources=add_donors(raw,subsets,targets,genes)
    y,_=measured(train_file,"train",train,genes);exclude_self(y,train,columns)
    center,radius=moments(y)
    model=dict(genes=np.array(genes),sources=np.array(list(sources)),center=center,radius=radius,
               weight=weight,gain=gain,control=control_mean(train_file,genes),rule=np.array(frozen["selected"]))
    for name,x in sources.items():
        mu,scale,known=source_moments(x[indices],train,columns)
        model.update({name+"_mu":mu,name+"_scale":scale,name+"_known":known})
    with np.load(bankfile) as original:
        test=original["test_targets"].tolist();ii=[targets.index(t) for t in test]
        outputs=predict(model,{k:x[ii] for k,x in sources.items()},test)
        if not np.array_equal(outputs["delta"],original["test"]):
            raise ValueError("Portable predictions differ from the sealed 100-target forecast")
    np.savez_compressed(model_path,**model)
    np.savez_compressed(render,**outputs)


def named(model_path,raw,subsets,target,out):
    reg=load(raw/"axis.json.gz")
    if target not in reg["targets"]:raise ValueError(f"Unknown archived target {target}")
    i=reg["targets"].index(target)
    with np.load(model_path) as model:
        if reg["genes"]!=model["genes"].tolist():raise ValueError("Archived gene axis differs")
        sources=add_donors(raw,subsets,reg["targets"],reg["genes"])
        result=predict(model,{k:x[[i]] for k,x in sources.items()},[target])
    np.savez_compressed(out,**result)


def donor_file(model_path,input_path,target,out):
    with np.load(model_path) as model,np.load(input_path) as supplied:
        if supplied["genes"].tolist()!=model["genes"].tolist():
            raise ValueError("Gene names and order must match the fitted model")
        names=supplied["targets"].tolist()
        if names.count(target)!=1:raise ValueError("Expected one matching donor target name")
        i=names.index(target)
        found={k:supplied[k][[i]] for k in model["sources"].tolist() if k in supplied}
        result=predict(model,found,[target])
    np.savez_compressed(out,**result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);sub=cli.add_subparsers(dest="mode",required=True)
    for n,args in (("export",("raw","subsets","train_file","lockfile","bankfile","model_path","render")),
                   ("named",("model_path","raw","subsets","target","out")),
                   ("donor-file",("model_path","input_path","target","out"))):
        p=sub.add_parser(n)
        for a in args:p.add_argument(a,type=str if a=="target" else Path)
    options=vars(cli.parse_args());mode=options.pop("mode")
    {"export":export,"named":named,"donor-file":donor_file}[mode](**options)

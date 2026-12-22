"""Train and compare fixed donor-to-H1 response maps on the original target split."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from competitive_arc_reference import DEV, digest, read_splits, upstream
from competitive_arc_reference_pds import Profiles, compare_ranks, published
from competitive_arc_reference_source import SOURCES
from competitive_crispri import dump, load


GAINS=(.5,1.,2.,4.,8.,16.)
EXTERNAL_TARGETS=("ETV4","FOXH1","PRDM14","SALL4","SOX2","ZBTB39","ZNF286A","ZNF92")


def ranks(truth, pred, targets, genes):
    """Fast equivalent to the historical L1 kernel during validation selection."""
    distance=cdist(pred,truth,metric="cityblock")
    columns={g:i for i,g in enumerate(genes)}
    for i,t in enumerate(targets):
        if t in columns:
            j=columns[t]
            distance[i]-=np.abs(pred[i,j]-truth[:,j])
    order=np.argsort(distance,axis=1)
    return 1-np.argmax(order==np.arange(len(targets))[:,None],axis=1)/len(targets)


def calibrate(source, truth, training_index, training_names, genes):
    """Fit donor-specific gene slopes with an eight-observation pooled prior."""
    x=source[training_index].astype(float)
    available=np.isfinite(x)
    columns={g:i for i,g in enumerate(genes)}
    for i,t in enumerate(training_names):
        if t in columns:
            available[i,columns[t]]=False
    count=available.sum(axis=0)
    x=np.where(available,x,0.)
    y=np.where(available,truth,0.)
    mean_x=x.sum(axis=0)/np.maximum(count,1)
    mean_y=y.sum(axis=0)/np.maximum(count,1)
    dx=np.where(available,x-mean_x,0.)
    dy=np.where(available,y-mean_y,0.)
    variance=np.sum(dx*dx,axis=0)
    covariance=np.sum(dx*dy,axis=0)
    pooled=np.sum(covariance)/max(np.sum(variance),1e-15)
    prior=8*variance/np.maximum(count-1,1)
    slope=np.divide(covariance+prior*pooled,variance+prior,
                    out=np.full(variance.shape,pooled),where=variance+prior>0)
    pred=mean_y+(source-mean_x)*np.maximum(slope,0.)
    pred[:,count==0]=np.nan
    return pred.astype(np.float32)


def mean_available(arrays):
    stack=np.stack(arrays)
    n=np.isfinite(stack).sum(axis=0)
    return np.divide(np.nansum(stack,axis=0),n,out=np.full(n.shape,np.nan,dtype=np.float32),where=n>0)


def measured(path, split, targets, genes):
    with np.load(path) as a:
        if a["generation"].item()!=SOURCES[split][2]:raise ValueError("Wrong original H1 split")
        groups=a["groups"].tolist();readouts=a["genes"].tolist()
        if set(groups)!=set(targets)|{"non-targeting"} or set(readouts)!=set(genes):
            raise ValueError("Original single-cell axes differ")
        col={g:j for j,g in enumerate(readouts)};idx=[col[g] for g in genes]
        mean=a["mean"][:,idx]
        control=mean[groups.index("non-targeting")]
        y=mean[[groups.index(t) for t in targets]]-control
        sd=a["control_sd"][idx] if "control_sd" in a else None
    return y,sd


def add_donors(raw, subsets, targets, genes):
    effects={}
    for name in DEV:
        with np.load(raw/f"effect_{name}.npz") as a:effects[name]=a["effect"]
    for name in ("nour","feng_genome"):
        merged=np.full((len(targets),len(genes)),np.nan,dtype=np.float32)
        used=np.zeros(len(targets),dtype=bool)
        for split in ("development","validation","test"):
            with np.load(subsets/split/(name+".npz")) as a:
                if a["split"].item()!=split or a["genes"].tolist()!=genes or a["targets"].tolist()!=targets:
                    raise ValueError("Unexpected independent donor axes or split")
                x=a["effect"]
                available=np.isfinite(x).any(axis=1)
                if np.any(used & available):raise ValueError("Donor intervention assigned to two partitions")
                merged[available]=x[available];used|=available
        effects[name]=merged
    return effects


def fit(raw, subsets, train_file, validation_file, forecast, selection, external=None):
    reg=load(raw/"axis.json.gz");genes,targets=reg["genes"],reg["targets"]
    split=read_splits(raw)
    train,val,test=[sorted(split[n]) for n in ("Training","Validation","Test")]
    at={t:i for i,t in enumerate(targets)}
    ids=lambda labels:[at[t] for t in labels]
    y_train,sd=measured(train_file,"train",train,genes)
    y_val,_=measured(validation_file,"validation",val,genes)
    center=y_train.mean(axis=0).astype(np.float32)
    sources=add_donors(raw,subsets,targets,genes)
    coverage={n:{"test_targets":int(np.isfinite(x[ids(test)]).any(axis=1).sum()),
                 "readouts":int(np.isfinite(x).any(axis=0).sum())} for n,x in sources.items()}
    units=dict(sources,nour=(sources["nour"]*sd).astype(np.float32))
    learned={n:calibrate(x,y_train,ids(train),train,genes) for n,x in units.items()}
    candidates={}
    for family,frames in (("unit",units),("fitted",learned)):
        for panel,names in (("nour",["nour"]),("feng",["feng_genome"]),("four",DEV),
                            ("ipsc",["nour","feng_genome"]),("six",list(frames))):
            mean=mean_available([frames[n] for n in names])
            candidates[family+"_"+panel]=np.where(np.isfinite(mean),mean,center).astype(np.float32)

    linear=upstream(raw,"linear")
    recipient=pd.DataFrame(y_train,index=train,columns=genes)
    for key,frames in (("liu_four",{k:sources[k] for k in DEV}),("liu_six",sources),
                       ("liu_six_calibrated",learned)):
        tables={k:pd.DataFrame(x,index=targets,columns=genes) for k,x in frames.items()}
        tables["H1"]=recipient
        embedding=linear.perturbation_embedding(tables,"H1",linear.K_PERT)
        fitted=linear.linear_from_other_screens(tables,"H1",train,targets,embedding)
        candidates[key]=np.where(np.isfinite(fitted.values),fitted.values,center).astype(np.float32)

    prog={};predictions={};vi,ti=ids(val),ids(test)
    for key,x in candidates.items():
        trial=[]
        for gain in GAINS:
            prediction=center+gain*(x[vi]-center)
            value=float(np.mean(ranks(y_val,prediction,val,genes)))
            error=float(np.mean(np.abs(y_val-prediction)))
            trial.append(dict(gain=gain,pds=value,mae=error))
        # Nominal error resolves ties between methods, then smaller gain.
        nominal=next(r for r in trial if r["gain"]==1.)
        chosen=min(trial,key=lambda r:(-r["pds"],r["gain"]))
        prog[key]=dict(grid=trial,nominal_mae=nominal["mae"],chosen=chosen)
        predictions[key+"_unit_gain"]=x[ti]
        predictions[key+"_selected_gain"]=center+chosen["gain"]*(x[ti]-center)
    def best(names):
        return min(names,key=lambda k:(-prog[k]["chosen"]["pds"],prog[k]["nominal_mae"],prog[k]["chosen"]["gain"],k))
    selected=best(prog)
    best_liu=best([k for k in prog if k.startswith("liu_")])
    best_new=best([k for k in prog if not k.startswith("liu_")])
    predictions.update(targets=np.array(test),genes=np.array(genes))
    np.savez_compressed(forecast,**predictions)
    if external is not None:
        external_methods=[selected,best_liu,"unit_four","unit_nour","fitted_six"]
        bank={"targets":np.array(EXTERNAL_TARGETS),"genes":np.array(genes),
              "training_mean":center,"selected":np.array(selected),"best_liu":np.array(best_liu)}
        for key in external_methods:
            x=candidates[key][ids(EXTERNAL_TARGETS)]
            bank[key+"_unit_gain"]=x
            bank[key+"_selected_gain"]=center+prog[key]["chosen"]["gain"]*(x-center)
        np.savez_compressed(external,**bank)
    dump(selection,dict(selected=selected,strongest_liu=best_liu,strongest_transfer=best_new,
                        validation=prog,coverage=coverage,sha256=digest(forecast),n_train=len(train),n_validation=len(val)))


def score(raw, truthfile, forecast, selection, basefile, out):
    sealed=load(selection)
    if sealed["sha256"]!=digest(forecast):raise ValueError("Forecast changed after validation")
    baseline=load(basefile)
    pds=published(raw/"arc_cell_eval_066.zip")
    scores={}
    with np.load(forecast) as bank:
        targets=bank["targets"].tolist();genes=bank["genes"].tolist()
        truth,_=measured(truthfile,"test",targets,genes)
        for key in bank.files:
            if key in ("targets","genes"):continue
            pred=bank[key]
            # Final scores always use the literal historical implementation.
            per=pds(Profiles(truth,pred,targets,genes),metric="l1",exclude_target_gene=True)
            if not np.allclose([per[t] for t in targets],ranks(truth,pred,targets,genes),rtol=0,atol=1e-12):
                raise ValueError("Fast selection kernel disagrees with the upstream ranks")
            vals=np.array(list(per.values()))
            scores[key]=dict(mean_pds=float(vals.mean()),mae=float(np.abs(truth-pred).mean()),
                             top1=int(np.sum(vals==1)),top10=int(np.sum(vals>=.91)),per_target=per)
    champion=sealed["selected"]+"_selected_gain"
    refs={k:d["per_target"] for k,d in baseline["scores"].items()}
    for k in (sealed["strongest_liu"],sealed["strongest_transfer"]):
        refs[k+"_selected_gain"]=scores[k+"_selected_gain"]["per_target"]
    paired={k:compare_ranks(scores[champion]["per_target"],v) for k,v in refs.items()}
    dump(out,dict(selected=champion,selected_liu=sealed["strongest_liu"],selected_transfer=sealed["strongest_transfer"],
                  scores=scores,paired=paired,sha256=sealed["sha256"]))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);sub=cli.add_subparsers(dest="mode",required=True)
    for name,args in (("fit",("raw","subsets","train_file","validation_file","forecast","selection")),
                      ("score",("raw","truthfile","forecast","selection","basefile","out"))):
        p=sub.add_parser(name)
        for arg in args:p.add_argument(arg,type=Path)
        if name=="fit":p.add_argument("--external",type=Path)
    options=vars(cli.parse_args());mode=options.pop("mode")
    {"fit":fit,"score":score}[mode](**options)

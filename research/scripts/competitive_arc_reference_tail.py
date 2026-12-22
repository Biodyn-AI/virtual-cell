"""H1 target retrieval from centered, reliability-weighted, bounded donor signatures."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from competitive_arc_reference import digest,read_splits
from competitive_arc_reference_kolf import EXTERNAL_TARGETS, add_donors, mean_available, measured, ranks
from competitive_arc_reference_pds import Profiles,compare_ranks,published
from competitive_crispri import dump,load


RULES={f"k{k:g}_w{w}_tail{tail:g}_a{amp:g}":(k,w,tail,amp)
       for k,w,tail,amp in product((.5,1.),(0,1),(.05,.25,1.),(1.,4.,16.))}
PUBLISHED_REFERENCES=("Liu_original_linear","Luan_V5","liu_six_calibrated_selected_gain",
                      "liu_six_calibrated_unit_gain","unchanged_TRAIN_control","unit_six_selected_gain","unit_six_unit_gain")


def moments(values):
    ok=np.isfinite(values);n=ok.sum(axis=0)
    mu=np.nansum(values,axis=0,dtype=float)/np.maximum(n,1)
    dx=np.where(ok,values-mu,0.)
    rms=np.sqrt(np.sum(dx*dx,axis=0)/np.maximum(n,1))
    return mu,rms


def exclude_self(x,targets,columns):
    for i,t in enumerate(targets):
        if t in columns:x[i,columns[t]]=np.nan


def signed_tail(evidence,targets,genes,fraction):
    values=evidence.copy();columns={g:i for i,g in enumerate(genes)}
    exclude_self(values,targets,columns)
    if fraction==1.:return np.nan_to_num(values)
    keep=np.zeros_like(values)
    for i,row in enumerate(values):
        n=max(1,int(np.ceil(np.isfinite(row).sum()*fraction/2)))
        for choices,sign in ((np.flatnonzero(row<0),-1),(np.flatnonzero(row>0),1)):
            if len(choices)>n:
                top=np.argpartition(sign*row[choices],-n)[-n:]
                choices=choices[top]
            keep[i,choices]=row[choices]
    return keep


def source_moments(values,train,columns):
    learning=values.copy()
    exclude_self(learning,train,columns)
    mu,sd=moments(learning)
    scale=np.maximum(sd,.5*np.median(sd[sd>0]))
    return mu,scale,np.isfinite(learning).any(axis=0)


def combine(kolf,other,k):
    return np.where(np.isfinite(kolf)&np.isfinite(other),k*kolf+(1-k)*other,
                    np.where(np.isfinite(kolf),kolf,other))


def candidates(sources,targets,genes,train,truth,query,control,rules):
    ti={t:i for i,t in enumerate(targets)};columns={g:i for i,g in enumerate(genes)}
    learn=[ti[t] for t in train];ask=[ti[t] for t in query]
    y=truth.copy()
    exclude_self(y,train,columns)
    center,radius=moments(y)
    z={}
    for name,x in sources.items():
        mu,scale,known=source_moments(x[learn],train,columns)
        z[name]=((x-mu)/scale).astype(np.float32)
        z[name][:,~known]=np.nan
    other=mean_available([v for k,v in z.items() if k!="nour"])
    kolf=z["nour"]
    abundance=np.sqrt(control/(control+.5))
    for k in sorted({RULES[r][0] for r in rules}):
        blend=combine(kolf,other,k)
        tr=blend[learn].copy();exclude_self(tr,train,columns)
        valid=np.isfinite(tr)&np.isfinite(y)
        xx=tr-moments(np.where(valid,tr,np.nan))[0];yy=y-moments(np.where(valid,y,np.nan))[0]
        xx=np.where(valid,xx,0.);yy=np.where(valid,yy,0.)
        denom=np.sqrt(np.sum(xx**2,axis=0)*np.sum(yy**2,axis=0))
        corr=np.divide(np.sum(xx*yy,axis=0),denom,out=np.zeros(len(genes)),where=denom>0)
        n=valid.sum(axis=0)
        reliability=abundance*(.25+.75*np.maximum(0,corr)*n/(n+20))
        observed=blend[ask]
        for w in sorted({RULES[r][1] for r in rules if RULES[r][0]==k}):
            signal=observed*reliability if w else observed
            for tail in sorted({RULES[r][2] for r in rules if RULES[r][:2]==(k,w)}):
                direction=np.tanh(signed_tail(signal,query,genes,tail))
                for key in rules:
                    wanted_k,wanted_w,wanted_tail,amplitude=RULES[key]
                    if (wanted_k,wanted_w,wanted_tail)==(k,w,tail):
                        yield key,(center+amplitude*radius*direction).astype(np.float32)


def fit(raw,subsets,train_file,val_file,output,seal):
    reg=load(raw/"axis.json.gz");genes,targets=reg["genes"],reg["targets"];split=read_splits(raw)
    train,val,test=[sorted(split[k]) for k in ("Training","Validation","Test")]
    ytr,_=measured(train_file,"train",train,genes);yv,_=measured(val_file,"validation",val,genes)
    with np.load(train_file) as a:
        jj={g:i for i,g in enumerate(a["genes"].tolist())}
        control=a["mean"][a["groups"].tolist().index("non-targeting"),[jj[g] for g in genes]]
    sources=add_donors(raw,subsets,targets,genes)
    by_hash=sorted(range(len(train)),key=lambda i:sha256(("arc-rna-quantitative-v1/"+train[i]).encode()).digest())
    oof={r:np.empty(ytr.shape,np.float32) for r in RULES}
    for fold in range(5):
        held=sorted(by_hash[fold::5]);use=sorted(set(range(len(train)))-set(held))
        for r,x in candidates(sources,targets,genes,[train[i] for i in use],ytr[use],[train[i] for i in held],control,RULES):
            oof[r][held]=x
    def metric(y,x,t):
        return dict(pds=float(ranks(y,x,t,genes).mean()),mae=float(np.abs(y-x).mean()))
    def ordering(k,report):return -report[k]["pds"],report[k]["mae"],RULES[k][-1],k
    training={k:metric(ytr,x,train) for k,x in oof.items()};del oof
    top=sorted(training,key=lambda k:ordering(k,training))[:3]
    query=sorted(set(val+test+list(EXTERNAL_TARGETS)))
    vi=[query.index(g) for g in val];pred=dict(candidates(sources,targets,genes,train,ytr,query,control,top))
    validation={k:metric(yv,x[vi],val) for k,x in pred.items()}
    chosen=min(top,key=lambda k:ordering(k,validation))
    bank={"test":pred[chosen][[query.index(t) for t in test]],
          "external":pred[chosen][[query.index(t) for t in EXTERNAL_TARGETS]],"genes":np.array(genes),
          "test_targets":np.array(test),"external_targets":np.array(EXTERNAL_TARGETS)}
    np.savez_compressed(output,**bank)
    dump(seal,dict(selected=chosen,training_oof=training,validation=validation,shortlist=top,sha256=digest(output)))


def control_mean(path,genes):
    with np.load(path) as saved:
        order={g:i for i,g in enumerate(saved["genes"].tolist())}
        ntc=saved["groups"].tolist().index("non-targeting")
        return saved["mean"][ntc,[order[g] for g in genes]]


def score(raw,train_file,truthfile,bankfile,seal,luan_file,previous,out):
    locked=load(seal);known=load(luan_file);old=load(previous)
    if digest(bankfile)!=locked["sha256"]:raise ValueError("Unsealed ranking model")
    with np.load(bankfile) as b:targets=b["test_targets"].tolist();genes=b["genes"].tolist();pred=b["test"]
    truth,_=measured(truthfile,"test",targets,genes)
    kernel=published(raw/"arc_cell_eval_066.zip")
    pds=kernel(Profiles(truth,pred,targets,genes),metric="l1",exclude_target_gene=True)
    mae=dict(zip(targets,np.abs(pred-truth).mean(axis=1)))
    train_control=control_mean(train_file,genes);test_control=control_mean(truthfile,genes)
    absolute=pred+train_control
    absolute_errors=np.abs(absolute-(truth+test_control)).mean(axis=1)
    floored=np.maximum(0,absolute)
    floor_pds=kernel(Profiles(truth,floored-train_control,targets,genes),metric="l1",exclude_target_gene=True)
    if targets!=known["targets"]:raise ValueError("Unexpected archived Luan axis")
    refs={key:dict(zip(targets,known["metrics"][key]["pds"])) for key in PUBLISHED_REFERENCES}
    for key in ("liu_six_calibrated_selected_gain","unit_six_selected_gain","unit_four_selected_gain"):
        refs[key]=old["scores"][key]["per_target"]
    paired={k:compare_ranks(pds,v) for k,v in refs.items()}
    absolute_mae={k:float(np.mean(known["metrics"][k]["mae"])) for k in PUBLISHED_REFERENCES}
    scores=list(pds.values())
    dump(out,dict(selected=locked["selected"],mean_pds=float(np.mean(scores)),per_target=pds,
                  top1=int(np.sum(np.array(scores)==1)),top10=int(np.sum(np.array(scores)>=.91)),
                  mae=float(np.mean(list(mae.values()))),per_target_mae=mae,paired_pds=paired,sha256=locked["sha256"],
                  absolute_mean_mae=float(absolute_errors.mean()),reference_absolute_mean_mae=absolute_mae,
                  negative_mean_entries=int((absolute<0).sum()),floor_mean_pds=float(np.mean(list(floor_pds.values()))),
                  floor_absolute_mean_mae=float(np.abs(floored-(truth+test_control)).mean())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="stage",required=True)
    for n,args in (("fit",("raw","subsets","train_file","val_file","output","seal")),
                   ("score",("raw","train_file","truthfile","bankfile","seal","luan_file","previous","out"))):
        spec=sub.add_parser(n)
        for k in args:spec.add_argument(k,type=Path)
    values=vars(p.parse_args());stage=values.pop("stage");{"fit":fit,"score":score}[stage](**values)

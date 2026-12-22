"""Fit, compare, and apply 24/48-hour living-cell count forecasts."""
import argparse
import hashlib
import importlib.util
import re
from collections import Counter, defaultdict
from datetime import datetime
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

from count_warning import drug_keys, read_assay
from count_warning_replication import curves_for
from lineage_clock import save


DIP_FILE="thunor_dip_a1e7e3f7.py"
DIP_HASH="426f7882bfc389d247bde21fdf02e9fe3625e085cffae4746c610816b1f48379"
HOWARD_FILE="howard-d854c652.zip"
HOWARD_HASH="caab65181f6929bd2ddfd0e0bf9016dfc214ddf3b028dd2e41695c5fbf752c85"
DEV=("Harvard","HTS001","HTS007","HTS031")
FEATURES=("origin","start_log","initial_log","length","cadence","r4","r8","r16","r24",
          "dip","fit_gap","jitter","peer_n","peer_r8","peer_r16","peer_r24","peer_dip")
RATES=("r4","r8","r16","r24","dip")
BLOCKED=set().union(*(drug_keys(n) for n in ("Doxorubicin","Cisplatin","Fluorouracil","Adriamycin")))


def checked(path,digest):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(f"Unexpected scientific source file {path.name}")
    return path


def upstream_dip(raw):
    path=checked(raw/DIP_FILE,DIP_HASH)
    spec=importlib.util.spec_from_file_location("thunor_count_benchmark",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._expt_dip_inner


def build_prefix(times,counts,cutoff,dip):
    lo=np.searchsorted(times,0.)
    end=np.searchsorted(times,cutoff,side="right")
    t,y=times[lo:end],counts[lo:end]
    if len(t)<4 or t[-1]<cutoff-8 or t[-1]-t[0]<24 or not np.isfinite(y).all() or min(y)<=0:
        return None
    if np.any(np.diff(t)<=0):
        raise ValueError("Measurements need unique, increasing times")
    ylog=np.log2(y)
    last=float(t[-1])
    slope,_,_,intercept=dip(t,ylog)
    if not np.isfinite(slope):
        return None
    # The DIP reference operates on log2(count); growth features and outcomes use a one-count offset.
    log1=np.log2(1+y)
    p=dict(origin=last,start=float(y[-1]),start_log=float(log1[-1]),initial_log=float(log1[0]),
           length=len(t),cadence=float(np.median(np.diff(t))),dip=float(24*slope),
           fit_gap=float(slope*last+intercept-ylog[-1]),
           jitter=float(np.median(abs(np.diff(log1)-slope*np.diff(t)))))
    for h in (4,8,16,24):
        past=np.interp(last-h,t,y)
        p[f"r{h}"]=float((log1[-1]-np.log2(1+past))*24/h)
    return p


def future_change(times,counts,origin,start,horizon):
    end=origin+horizon
    idx=np.searchsorted(times,end)
    if idx>=len(times) or idx==0 or (times[idx]!=end and times[idx]-times[idx-1]>12):
        return None
    value=np.interp(end,times,counts)
    return float(np.log2((1+value)/(1+start))) if np.isfinite(value) and value>=0 else None


def add_peers(p,peers):
    available=[v for v in peers if v is not None]
    out=dict(p,peer_n=len(available))
    for k in ("r8","r16","r24","dip"):
        out["peer_"+k]=float(np.median([v[k] for v in available])) if available else p[k]
    return out


def howard(raw):
    # The source notes list treatment timestamps; its elapsed column starts at initial imaging.
    doses_at={"BT474":datetime(2018,10,28,22,30),"MCF7":datetime(2018,8,16,14,20),
              "MDA-MB-231":datetime(2019,4,7,13,15)}
    output={}
    with ZipFile(checked(raw/HOWARD_FILE,HOWARD_HASH)) as archive:
        for line,start in doses_at.items():
            tail="/Raw Data/"+line+"_Drug_Concentration.xlsx"
            paths=[p for p in archive.namelist() if p.endswith(tail)]
            if len(paths)!=1:
                raise ValueError(f"Expected unique original concentration experiment for {line}")
            book=load_workbook(BytesIO(archive.read(paths[0])),read_only=True,data_only=True)
            try:
                stream=iter(book["Raw Data"].values)
                header=next(r for r in stream if r[0]=="Date Time" and r[1]=="Elapsed")
                records=[r for r in stream if isinstance(r[0],datetime)]
                t=np.array([(r[0]-start).total_seconds()/3600 for r in records])
                if not len(t) or np.any(np.diff(t)<=0):
                    raise ValueError("Check Texas measurement clocks")
                for col,label in enumerate(header):
                    well=re.search(r"\(([A-P]\d+)\)\s*$",str(label))
                    if not well:
                        continue
                    dose=re.search(r"Dox\s+(\d+(?:\.\d+)?)\s*nM",str(label),re.I)
                    if not dose and not re.search(r"/ well\s*\([A-P]\d+\)\s*$",str(label)):
                        continue
                    y=np.array([r[col] if isinstance(r[col],(int,float)) else np.nan for r in records])
                    key=(line,line,"Doxorubicin" if dose else "Control",float(dose.group(1)) if dose else 0.,well.group(1))
                    if key in output:
                        raise ValueError(f"Duplicate well {key}")
                    output[key]=(t,y)
            finally:
                book.close()
    return output


def sample(raw,screens,clocks,dip):
    rows=[]
    for screen in screens:
        if screen=="Texas":
            curves=howard(raw)
        elif screen in ("Harvard","Gutu"):
            curves=curves_for(raw,screen)
        else:
            curves=read_assay(raw,screen)
        groups=defaultdict(list)
        for key in curves:
            if key[3]>0 and not (screen in DEV and drug_keys(key[2]) & BLOCKED):
                groups[key[:4]].append(key)
        for keys in groups.values():
            cache={}
            def cached(key,clock):
                ck=(key,clock)
                if ck not in cache:
                    cache[ck]=build_prefix(*curves[key],clock,dip)
                return cache[ck]
            for key in keys:
                t,y=curves[key]
                for clock in clocks:
                    p=cached(key,clock)
                    if p is None:
                        continue
                    peers=[cached(k,p["origin"]) for k in keys if k!=key]
                    features=add_peers(p,peers)
                    for horizon in (24,48):
                        label=future_change(t,y,p["origin"],p["start"],horizon)
                        if label is not None:
                            rows.append(dict(features,screen=screen,plate=key[0],line=key[1],drug=key[2],
                                             dose=key[3],well=key[4],clock=clock,horizon=horizon,y=label))
    return rows


def model_matrix(rows):
    return np.asarray([[r[k] for k in FEATURES] for r in rows])


def anchor(rows,horizon):
    return np.array([.5*(r["r16"]+r["peer_r16"])*horizon/24 for r in rows])


def forecast_model(model,x,base):
    if model["kind"]=="ridge":
        pred=(np.clip((x-np.array(model["center"]))/np.array(model["scale"]),-8,8)
              @ np.array(model["coef"])+model["intercept"])
    else:
        pred=np.full(len(x),model["base"],dtype=float)
        for tree in model["trees"]:
            # Traverse groups together; the exported leaves already store the learning rate.
            work=[(0,np.arange(len(x)))]
            while work:
                j,idx=work.pop()
                node=tree[j]
                if node[0] is None:
                    pred[idx]+=node[1]
                elif len(idx):
                    column,threshold,left,right=node
                    choose=x[idx,column]<=threshold
                    work.extend([(left,idx[choose]),(right,idx[~choose])])
    return base+model["weight"]*pred if model["residual"] else pred


def portable_tree(estimator):
    """Export sklearn nodes so deployment only needs NumPy."""
    trees=[]
    for stage in estimator._predictors:
        nodes=[]
        for n in stage[0].nodes:
            nodes.append([None,float(n["value"])] if n["is_leaf"] else
                         [int(n["feature_idx"]),float(n["num_threshold"]),int(n["left"]),int(n["right"])])
        trees.append(nodes)
    return dict(kind="tree",base=float(estimator._baseline_prediction[0,0]),trees=trees)


def fitted(rows,h,kind,config,residual):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge

    x=model_matrix(rows)
    y=np.array([r["y"] for r in rows])
    anchors=anchor(rows,h)
    if residual:
        y=y-anchors
    # Match the macro-screen scientific estimand, with each plate/chemical condition contributing equally.
    counts=Counter((r["screen"],r["plate"],r["drug"]) for r in rows)
    per_screen=Counter(k[0] for k in counts)
    w=np.array([1/(per_screen[r["screen"]]*counts[r["screen"],r["plate"],r["drug"]]) for r in rows])
    w*=len(w)/w.sum()
    if kind=="ridge":
        center=np.average(x,axis=0,weights=w)
        scale=np.maximum(.001,np.sqrt(np.average((x-center)**2,axis=0,weights=w)))
        z=np.clip((x-center)/scale,-8,8)
        strength=([1.,100.] if residual else [.1,1.,100.,1000.])[config//2 if residual else config]
        estimator=Ridge(alpha=strength).fit(z,y,sample_weight=w)
        bank=dict(kind=kind,center=center.tolist(),scale=scale.tolist(),coef=estimator.coef_.tolist(),
                  intercept=float(estimator.intercept_))
    else:
        leaves,reg=([(7,1.),(15,10.)] if residual else [(7,1.),(7,10.),(15,1.),(15,10.)])[config//2 if residual else config]
        estimator=HistGradientBoostingRegressor(loss="absolute_error",learning_rate=.08,max_iter=90,
                max_leaf_nodes=leaves,min_samples_leaf=40,l2_regularization=reg,early_stopping=False,
                random_state=412).fit(x,y,sample_weight=w)
        bank=portable_tree(estimator)
    bank.update(residual=residual,weight=(.5,1.)[config%2] if residual else 1.,config=config)
    fitted_x=z if kind=="ridge" else x
    expected=estimator.predict(fitted_x)
    if residual:
        expected=anchors+bank["weight"]*expected
    np.testing.assert_allclose(forecast_model(bank,x,anchors),expected,atol=1e-10)
    return bank


def analytical(rows,h):
    predictions={"persistence":np.zeros(len(rows))}
    for key in RATES:
        predictions[key]=np.array([r[key]*h/24 for r in rows])
    predictions["dip_fitted"]=predictions["dip"]+np.array([r["fit_gap"] for r in rows])
    predictions["dip_replicates"]=np.array([.5*(r["dip"]+r["peer_dip"])*h/24 for r in rows])
    predictions["project_replicate16"]=anchor(rows,h)
    return predictions


def lower_bound(rows,pred):
    return np.maximum(pred,-np.array([r["start_log"] for r in rows]))


def condition_means(rows,pred):
    y=np.array([r["y"] for r in rows])
    err=abs(lower_bound(rows,pred)-y)
    groups=defaultdict(list)
    for r,e in zip(rows,err):
        groups[r["screen"],r["plate"],r["drug"]].append(e)
    return {k:float(np.mean(v)) for k,v in groups.items()}


def develop(raw,bank_out,cv_out):
    donor=sample(raw,DEV,(36,60),upstream_dip(raw))
    bank,summary={},{}
    for h in (24,48):
        rows=[r for r in donor if r["horizon"]==h]
        scores=defaultdict(dict)
        for held in DEV:
            train=[r for r in rows if r["screen"]!=held]
            validate=[r for r in rows if r["screen"]==held]
            x=model_matrix(validate); baseline=anchor(validate,h)
            for key,p in analytical(validate,h).items():
                scores[key][held]=float(np.mean(list(condition_means(validate,p).values())))
            for kind in ("ridge","tree"):
                for residual in (False,True):
                    family=("residual_" if residual else "")+kind
                    for config in range(4):
                        model=fitted(train,h,kind,config,residual)
                        p=forecast_model(model,x,baseline)
                        scores[family+"_"+str(config)][held]=float(np.mean(list(condition_means(validate,p).values())))
        means={k:float(np.mean(list(v.values()))) for k,v in scores.items()}
        frozen={}
        for family in ("ridge","tree","residual_ridge","residual_tree"):
            selected=min(range(4),key=lambda i:means[family+"_"+str(i)])
            frozen[family]=fitted(rows,h,family.split("_")[-1],selected,family.startswith("residual"))
        selected_method=min(frozen,key=lambda k:means[k+"_"+str(frozen[k]["config"])])
        bank[str(h)]=dict(models=frozen,selected=selected_method,
                          selected_window=min(("r4","r8","r16","r24"),key=means.get))
        summary[str(h)]=dict(n=len(rows),folds=dict(scores),macro=means,selected=selected_method)
    save(bank_out,bank);save(cv_out,summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("cv",type=Path)
    args=parser.parse_args()
    develop(args.raw,args.bank,args.cv)

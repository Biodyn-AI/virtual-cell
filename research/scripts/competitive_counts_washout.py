"""Benchmark relative-growth forecasts after timed medium changes."""
import argparse
from collections import defaultdict
from datetime import datetime
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

from competitive_counts import HOWARD_FILE, HOWARD_HASH, checked, howard, upstream_dip
from competitive_counts_score import stats
from lineage_clock import load, save


WINDOWS=(8,16,24,32)
CLOCKS=(36,48,60,72,84,96,108)
DOSE={"BT474":35.,"MCF7":75.,"MDA-MB-231":200.}
ORIGINAL={"BT474":"GH1825","MCF7":"GH1818","MDA-MB-231":"GH1909"}
# First administration notes and explicit corrections from the nine original plate workbooks.
DATES={"BT474":[("GH1919",datetime(2019,7,3,13)),("GH1920",datetime(2019,7,3,13,10)),("GH1950",datetime(2019,12,16,12))],
       "MCF7":[("GH1910",datetime(2019,4,9,12,30)),("GH1911",datetime(2019,4,9,12,40)),("GH1915",datetime(2019,5,22,13,10))],
       "MDA-MB-231":[("GH1907",datetime(2019,3,31,17)),("GH1908",datetime(2019,4,7,13)),("GH2003",datetime(2020,1,28,13,45))]}
UCSF_HASH="cb0be98db6c82334811edf4178f00b455e74add6c864ff75433f10eb756a8614"


def uninterrupted(origin,horizon,gap_days):
    return gap_days is None or (gap_days>0 and origin+horizon<=24+gap_days*24-4)


def regression(t,z):
    # All calls use two or more distinct actual measurements from the same prefix.
    centered=t-t.mean()
    return float(24*np.dot(centered,z-z.mean())/np.dot(centered,centered))


def epoch_growth(times,counts,clock,reset,dip):
    good=(times>=0)&(times<=clock)
    t,y=times[good],counts[good]
    if len(t)<4 or clock-t[-1]>8 or min(y)<=0 or not np.isfinite(y).all():
        return None
    origin=t[-1]
    if origin-t[0]<24:
        return None
    z=np.log2(y)
    after=t>=reset
    if after.sum()<2 or t[-1]-t[after][0]<3:
        return None
    out=dict(origin=float(origin),start=float(y[-1]),age=float(origin-reset),
             published9=regression(t[-9:],z[-9:]))
    if callable(dip):
        slope,_,_,_=dip(t,z)
        out["dip"]=float(24*slope)
    for label,epoch in (("w",after),("unreset",np.ones(len(t),bool))):
        tt,zz=t[epoch],z[epoch]
        for width in WINDOWS:
            selected=tt>=origin-width
            if selected.sum()<2:
                selected[-2:]=True
            out[label+str(width)]=regression(tt[selected],zz[selected])
    return out


def joined(p,peers):
    peers=[v for v in peers if v]
    v=dict(p,peers=len(peers))
    for k in ("published9","dip",*["w"+str(w) for w in WINDOWS],*["unreset"+str(w) for w in WINDOWS]):
        values=[m[k] for m in peers]
        v["p_"+k]=.5*(p[k]+np.median(values)) if values else p[k]
    return v


def subset_plate(archive,line,index):
    tags=("Inter-Treatment_Interval_pt1","Inter-Treatment_Interval_pt2","Serial_Treatment")
    tail="/Raw Data/"+line+"_"+tags[index]+".xlsx"
    paths=[p for p in archive.namelist() if p.endswith(tail)]
    acq,at=DATES[line][index]
    book=load_workbook(BytesIO(archive.read(paths[0])),read_only=True,data_only=True)
    try:
        stream=iter(book["Raw Data"].values)
        if acq not in str(next(stream)[0]):
            raise ValueError(f"Unexpected plate in {tail}")
        header=next(r for r in stream if r[0]=="Date Time")
        records=[r for r in stream if isinstance(r[0],datetime)]
        t=np.array([(r[0]-at).total_seconds()/3600 for r in records])
        if np.any(np.diff(t)<=0):
            raise ValueError("Unexpected Texas clock ordering")
        out=[]
        for j,field in enumerate(header):
            well=re.search(r"\(([A-P]\d+)\)\s*$",str(field))
            arm=re.match(r"\s*(\d+)\s*(?:Day\s*)?(Int|Treat)",str(field),re.I)
            if not well or not arm:
                continue
            number=int(arm.group(1))
            if index==2 and number!=1 or index!=2 and number==0:
                continue
            group=arm.group(0).strip()
            y=np.array([r[j] if isinstance(r[j],(int,float)) else np.nan for r in records])
            out.append((acq,line,DOSE[line],group,well.group(1),None if index==2 else number,t,y))
        if not out:
            raise ValueError(f"No eligible labeled arms in {acq}")
        return out
    finally:
        book.close()


def texas_source(raw,held):
    if held:
        with ZipFile(checked(raw/HOWARD_FILE,HOWARD_HASH)) as archive:
            return [rec for line in DATES for i in range(3) for rec in subset_plate(archive,line,i)]
    return [(ORIGINAL[line],line,dose,str(dose),well,None,t,y)
            for (_,line,drug,dose,well),(t,y) in howard(raw).items() if dose>0]


def ucsf_source(raw):
    book=load_workbook(checked(raw/"ucsf-nutrient01.xlsx",UCSF_HASH),read_only=True,data_only=True)
    out=[]
    try:
        for name,line in (("3 - time courses PC9","PC9"),("4 - time courses A375","A375")):
            records=list(book[name].values)
            if records[0][0]!="MEAN" or records[43][0]!="STD":
                raise ValueError("Unexpected mean/SD section boundary")
            means=[r for r in records[5:43] if isinstance(r[0],(int,float))]
            t=np.array([r[0] for r in means],float)
            for j in range(2,len(records[1])):
                medium="|".join(str(records[i][j]) for i in (1,2,3))
                values=[r[j] for r in means]
                if not all(isinstance(v,(int,float)) for v in values):
                    continue
                # Every column is one replicate mean. Conditions are never used as pseudo-peer wells.
                out.append((line,line,1.,medium+"|column"+str(j),str(j),None,t,np.array(values,float)))
    finally:
        book.close()
    return out


def make_rows(raw,collection):
    dip=upstream_dip(raw)
    ucsf=collection=="UCSF"
    curves=ucsf_source(raw) if ucsf else texas_source(raw,held=collection=="Texas_hold")
    groups=defaultdict(list)
    for plate,line,dose,arm,well,gap,t,y in curves:
        groups[plate,line,dose,arm].append((well,gap,t,y))
    rows=[]
    for (plate,line,dose,arm),group in groups.items():
        reset=0 if ucsf else 24.
        clocks=(24,36,48) if ucsf else CLOCKS
        for clock in clocks:
            for i,(well,gap,t,y) in enumerate(group):
                p=epoch_growth(t,y,clock,reset,dip)
                if not p:
                    continue
                peers=[epoch_growth(tt,yy,p["origin"],reset,dip) for j,(_,_,tt,yy) in enumerate(group) if j!=i]
                state=joined(p,peers)
                for h in (24,48):
                    end=p["origin"]+h
                    if not uninterrupted(p["origin"],h,gap):
                        continue
                    index=np.searchsorted(t,end)
                    if index>=len(t) or (t[index]!=end and (index==0 or t[index]-t[index-1]>12)):
                        continue
                    end_y=np.interp(end,t,y)
                    if not np.isfinite(end_y) or end_y<=0:
                        continue
                    drug=arm.split("|")[1] if ucsf else "Doxorubicin"
                    rows.append(dict(state,screen=collection,plate=plate,line=line,dose=dose,drug=drug,arm=arm,
                                     well=well,clock=clock,horizon=h,y=float(np.log2(end_y/p["start"]))))
    return rows


def design(rows,reset):
    label="w" if reset else "unreset"
    x=[]
    for r in rows:
        short=r["p_"+label+"8"]
        m=r["p_"+label+"16"]; long=r["p_"+label+"32"]
        x.append([short,m,long,m-long,r[label+"8"]-short,np.log1p(r["age"] if reset else r["origin"])])
    return np.array(x)


def fit_ridge(rows,h,reset,config):
    x=design(rows,reset)
    y=np.array([r["y"] for r in rows])-x[:,0]*h/24
    line_counts={line:sum(r["line"]==line for r in rows) for line in {r["line"] for r in rows}}
    w=np.array([1/line_counts[r["line"]] for r in rows]);w*=len(w)/w.sum()
    center=np.average(x,axis=0,weights=w);scale=np.maximum(.001,np.sqrt(np.average((x-center)**2,axis=0,weights=w)))
    z=np.clip((x-center)/scale,-5,5)
    ybar=float(np.average(y,weights=w))
    strength=(3.,60.)[config//2]
    coef=np.linalg.solve(z.T@(z*w[:,None])+strength*np.eye(z.shape[1]),z.T@(w*(y-ybar)))
    return dict(center=center.tolist(),scale=scale.tolist(),coef=coef.tolist(),intercept=ybar,
                weight=(.5,1.)[config%2],reset=reset)


def project(model,rows,h):
    x=design(rows,model["reset"])
    z=np.clip((x-np.array(model["center"]))/np.array(model["scale"]),-5,5)
    return x[:,0]*h/24+model["weight"]*(z@np.array(model["coef"])+model["intercept"])


def baselines(rows,h):
    key=("dip","published9","p_dip","p_published9",
         *[prefix+str(w) for prefix in ("w","p_w","unreset","p_unreset") for w in WINDOWS])
    return dict({k:np.array([r[k]*h/24 for r in rows]) for k in key},persistence=np.zeros(len(rows)))


def freeze(raw,out):
    rows=make_rows(raw,"Texas_train")
    bank={}
    for h in (24,48):
        panel=[r for r in rows if r["horizon"]==h]
        cv=defaultdict(dict)
        for line in ORIGINAL:
            train=[r for r in panel if r["line"]!=line]
            held=[r for r in panel if r["line"]==line]
            y=np.array([r["y"] for r in held]); predictions=baselines(held,h)
            for reset in (False,True):
                for config in range(4):
                    model=fit_ridge(train,h,reset,config)
                    key=("epoch" if reset else "plain")+str(config)
                    predictions[key]=project(model,held,h)
            for k,p in predictions.items():
                cv[k][line]=float(np.mean(abs(p-y)))
        macro={k:float(np.mean(list(values.values()))) for k,values in cv.items()}
        models={}
        for reset,prefix in ((False,"plain"),(True,"epoch")):
            config=min(range(4),key=lambda c:macro[prefix+str(c)])
            models[prefix]=fit_ridge(panel,h,reset,config)
        choices={key:macro[key] for key in ("p_w8","p_w16","p_w24","p_w32")}
        choices["epoch"]=min(val for key,val in macro.items() if key.startswith("epoch"))
        bank[str(h)]=dict(models=models,selected=min(choices,key=choices.get),folds=cv,macro=macro,
                          training_n=len(panel))
    # Registry contains only completed, original concentration-screen cohorts.
    registry=defaultdict(list)
    for r in rows:
        key="|".join(str(r[k]) for k in ("line","dose","clock","horizon"))
        registry[key].append([r["y"],r["p_w8"]])
    bank["history"]={key:np.median(values,axis=0).tolist() for key,values in registry.items()}
    save(out,bank)


def evaluate(raw,bankfile,out):
    bank=load(bankfile)
    output={}
    for collection in ("Texas_hold","UCSF"):
        rows=make_rows(raw,collection)
        for h in (24,48):
            panel=[r for r in rows if r["horizon"]==h]
            b=bank[str(h)]
            pred=baselines(panel,h)
            for k,m in b["models"].items():
                pred[k]=project(m,panel,h)
            pred["chosen"]=pred[b["selected"]]
            for i,r in enumerate(panel):
                r["p"]={k:float(v[i]) for k,v in pred.items()}
                key="|".join(str(r[k]) for k in ("line","dose","clock","horizon"))
                if key in bank["history"]:
                    old,old_rate=bank["history"][key]
                    r["historical"]=old
                    r["historical_plus_rate"]=old+.5*(r["p_w8"]-old_rate)*h/24
        def metrics(sub):
            keys=set.intersection(*(set(r["p"]) for r in sub))
            preds={k:np.array([r["p"][k] for r in sub]) for k in sorted(keys)}
            summary=stats(sub,preds)
            for key in ("historical","historical_plus_rate"):
                paired=[r for r in sub if key in r]
                if paired:
                    summary[key]=stats(paired,dict({k:[r["p"][k] for r in paired] for k in keys},
                                                  **{key:[r[key] for r in paired]}))
            return summary
        summary={}
        for h in (24,48):
            target=[r for r in rows if r["horizon"]==h]
            by_name={"all":target}
            for line in sorted({r["line"] for r in target}):
                by_name[line]=[r for r in target if r["line"]==line]
            for plate in sorted({r["plate"] for r in target}):
                by_name[plate]=[r for r in target if r["plate"]==plate]
            for name,selected in (("early",[r for r in target if r["clock"]<=48]),
                                  ("late",[r for r in target if r["clock"]>48])):
                if selected:by_name[name]=selected
            summary[str(h)]={k:metrics(v) for k,v in by_name.items() if v}
        output[collection]=dict(summary=summary,rows=rows)
    save(out,output)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="mode",required=True)
    for cmd in ("freeze","evaluate"):
        p=sub.add_parser(cmd);p.add_argument("raw",type=Path)
        if cmd=="evaluate":p.add_argument("bank",type=Path)
        p.add_argument("out",type=Path)
    a=cli.parse_args()
    if a.mode=="freeze":freeze(a.raw,a.out)
    else:evaluate(a.raw,a.bank,a.out)

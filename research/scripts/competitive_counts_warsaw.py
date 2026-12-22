"""Test the Manchester-selected forecast against the Warsaw paper's prefix-fitted logistic law."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import least_squares
from scipy.special import expit

from competitive_counts import checked, upstream_dip
from competitive_counts_capacity import density_change
from competitive_counts_challengers import predict_direct
from competitive_counts_score import stats
from competitive_counts_washout import baselines, epoch_growth, joined, project
from lineage_clock import load, save


def paper_logistic(times,values,origin,h):
    good=times<=origin
    t=times[good]-origin;y=values[good]
    # The article's fixed 100% logistic equation is linear in time on the logit scale.
    # Estimate its two parameters by least squares in the original percent-confluence units.
    ylogit=np.log(np.clip(y/100,1e-6,1-1e-6)/np.clip(1-y/100,1e-6,1))
    rate,offset=np.polyfit(t,ylogit,1)
    fit=least_squares(lambda b:100*expit(b[0]+b[1]*t)-y,[offset,rate],max_nfev=400)
    prediction=max(np.finfo(float).tiny,100*expit(fit.x[0]+fit.x[1]*h))
    return float(np.log2(prediction/y[-1]))


def read_series(raw):
    path=checked(raw/"warsaw-MOESM5.xlsx","9ef536563c97642f0a4339454345761d35a62c21af1c6ce51974c048dad8a8d5")
    book=load_workbook(path,read_only=True,data_only=True)
    try:
        for sheet in book.sheetnames[1:3]:
            records=iter(book[sheet].values);header=next(records)
            stable="replicate code" in header
            for i,rec in enumerate(records):
                row=dict(zip(header,rec))
                if stable and row["H2O2"]!="NO":continue
                raw_t,raw_y=row["time_raw"],row["confluence_raw"]
                if not isinstance(raw_t,str) or not isinstance(raw_y,str):continue
                t_fields=raw_t.strip().rstrip(";").split(";");y_fields=raw_y.strip().rstrip(";").split(";")
                # Three rows have more slots than printed timestamps. Their alignment is ambiguous.
                if len(t_fields)!=len(y_fields):
                    continue
                pairs=[(float(tt.strip().replace(",",".")),float(yy.strip().replace(",",".")))
                       for tt,yy in zip(t_fields,y_fields) if tt.strip() and yy.strip()]
                t,y=np.array(pairs).T
                if len(t)<4 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
                    raise ValueError(f"Malformed raw time series in {sheet} row {i+2}")
                panel="stable_HEK293" if stable else "multiline"
                name=f"{panel}_row{i+2}"
                line="HEK293" if stable else row["cell_line"]
                condition="|".join(str(row[k]) for k in (("cell_line","TET","TET_days","H2O2") if stable else
                                                         ("cell_line","condition","condition_detail")))
                block=str(row["replicate code"]) if stable else condition
                peers=(panel,condition,block) if stable else (panel,name)
                yield panel,name,line,condition,block,peers,t,y
    finally:
        book.close()


def evaluate(raw,post,challenge,out):
    bank=load(post);direct=load(challenge);dip=upstream_dip(raw)
    series=list(read_series(raw));peer_groups=defaultdict(list)
    for _,name,_,_,_,group,t,y in series:peer_groups[group].append((name,t,y))
    rows=[]
    for sheet,name,line,condition,block,group,t,y in series:
        for clock in (24,36,60,84,108):
            p=epoch_growth(t,y,clock,0.,dip)
            if not p:continue
            peers=[epoch_growth(tt,yy,p["origin"],0.,dip) for other,tt,yy in peer_groups[group] if other!=name]
            state=joined(p,peers)
            for h in (24,48):
                end=p["origin"]+h; index=np.searchsorted(t,end)
                if index>=len(t) or (t[index]!=end and t[index]-t[index-1]>12):continue
                final=np.interp(end,t,y)
                if not np.isfinite(final) or final<=0:continue
                pred={k:float(v[0]) for k,v in baselines([state],h).items()}
                b=bank[str(h)];key=b["selected"]
                pred["texas"]=float(project(b["models"][key],[state],h)[0]) if key in b["models"] else pred[key]
                for k,v in direct[str(h)].items():pred[k]=float(predict_direct(v["model"],[state])[0])
                for law in ("exponential","gompertz","logistic"):
                    for w in ("last3",16,24):
                        pred[f"{law}_{w}"]=density_change(t,y,p["origin"],h,100.,w,law)
                pred["source_logistic"]=paper_logistic(t,y,p["origin"],h)
                pred["hybrid"]=.5*(pred["logistic_last3"]+pred["texas"])
                pred={k:min(float(np.log2(100./p["start"])),v) for k,v in pred.items()}
                pred["chosen"]=pred["texas" if h==24 else "logistic_last3"]
                rows.append(dict(plate=sheet,block=block,day=sheet+"|"+block,well=name,line=line,drug=condition,
                                 dose=1,horizon=h,clock=clock,y=float(np.log2(final/p["start"])),p=pred))
    summary={}
    for h in (24,48):
        panel=[r for r in rows if r["horizon"]==h]
        sub={"all":panel,"original_clocks":[r for r in panel if r["clock"]!=24],"24h_origin":[r for r in panel if r["clock"]==24]}
        for field in ("plate","line"):
            for key in sorted({r[field] for r in panel}):sub[key]=[r for r in panel if r[field]==key]
        summary[str(h)]={k:stats(rs,{m:[r["p"][m] for r in rs] for m in rs[0]["p"]}) for k,rs in sub.items() if rs}
    save(out,dict(scores=summary,forecasts=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","post","challenge","out"):p.add_argument(name,type=Path)
    a=p.parse_args();evaluate(a.raw,a.post,a.challenge,a.out)

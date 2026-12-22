"""Forecast cisplatin responses in new breast lines using prior count trajectories."""
import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import re

import numpy as np
from openpyxl import load_workbook

from count_external_onset import aligned, donor_at_dose, forecast, library, observed, past, summarize
from count_external_onset_source import checked, gutu, series
from hms48_source import digest
from lineage_clock import load, save

FILES = {
    "2021_DR_CAL51.xlsx": "7777cc0b3a4814aefd843aa9631129a09a79eb36849b362e884c4a7de66c1812",
    "2021_DR_HCC1143.xlsx": "28540abc19c0d35b2d7d2011ea5259ec3b3ef8dfd8c5726a2da1733559c2661c",
    "2021_DR_HCC1806.xlsx": "70d73d51a3e70c8c33cd19b480010f514b87423718c76ff4e6c985a0ad7b6b95",
    "2021_DR_HCC1937.xlsx": "5c952fa82c6860481bbe4f8f60c7793dfe0101a21b4d02971ff64db68ebd5f56",
    "2021_DR_HCC38.xlsx": "3ea058177e0abafe971e391d049e3c9feb12fdd0ff6b2d8fbad35cc8c45eeb05",
    "2021_DR_MCF10A.xlsx": "3fe96b3e44f7e8039fe390afc75ca5199e4353f95228e0d3dab872ca550bf8dc",
    "2021_DR_MCF7.xlsx": "255b26dd2afc5cb03308b7ba1f5a1a034fe66a600f264a4096878a933fea8d9d",
    "2021_DR_MDAMB231.xlsx": "fc938e5efee741a12ae26e627167ec17195f06073be21da4b6733021d08b2f41",
    "2021_DR_MDAMB468.xlsx": "973caf07ba6173e8f7e2129489e196a03bfee094d2c9b723e11c6ddbfdd15fd7",
    "2021_DR_SUM149PT.xlsx": "2c96a36139c741c08e7cf6f9b122fd2a0a3fb07ddcc831de5253374f9f8fae40",
}


def source(raw):
    output=[]
    for name,sha in FILES.items():
        book=load_workbook(checked(raw,(name,sha)),read_only=True,data_only=True)
        rows=iter(book["CellNr_1"].values); pre=[]
        for head in rows:
            if head[0]=="Date Time":break
            pre.append(str(head[0]))
        if not any("Nucleus Count (Per Image)" in v for v in pre):
            raise ValueError("Unknown count metric")
        rows=[r for r in rows if isinstance(r[0],datetime)]
        line=name.removeprefix("2021_DR_").removesuffix(".xlsx")
        if line=="MCF10A": times=[(r[0]-datetime(2021,10,29,17)).total_seconds()/3600 for r in rows]
        else: times=[r[1] for r in rows]
        # These single-line worksheets have one count block and one image-dispersion block.
        columns=head[2:2+(len(head)-2)//2]
        seen=set()
        for i,h in enumerate(columns,2):
            if not isinstance(h,str) or "Std Dev" in h:continue
            hit=re.search(r'Cisplatin ([\d.eE+-]+) µM',h,re.I)
            if not hit:continue
            dose=float(hit[1])
            if dose in seen:raise ValueError(f"Repeated dose in {name}")
            seen.add(dose)
            # Two MCF10A frames contain the instrument's large negative sentinel.
            values=np.array([r[i] for r in rows],float)
            valid=np.isfinite(values) & (values>=0)
            output.append(series(line,"Cisplatin",dose,f"col{i}",np.asarray(times)[valid],values[valid]))
        book.close()
    return output


def match_potency(prefix, dose, hour, curves):
    candidates=[]
    for d, donor in curves.items():
        delta,lag=aligned(prefix,donor,hour)
        times=hour+lag+np.array([-24,-16,-8,0])
        slopes=np.diff(np.interp(times,donor[:,0],donor[:,1]))
        cost=sum((slopes-np.diff(prefix))**2)+(.01*lag/4)**2+(.04*np.log2(d/dose))**2
        candidates.append((cost,abs(np.log2(d/dose)),d,delta,lag))
    _,_,effective,delta,lag=min(candidates)
    return float(delta),float(effective),int(lag)


def freeze(raw):
    historical=gutu(raw,0); bank=library(raw); groups={}
    for group in ("Gutu_dose","Gutu_stability"):
        curves=[c for c in historical if c["drug"]=="Cisplatin" and c["study"]==group]
        groups[group]={d:donor_at_dose(curves,"Cisplatin",d) for d in sorted(set(c["dose"] for c in curves))}
    output=[]
    for c in source(raw):
        dose=c["dose"]
        boundary=np.clip(dose,.27,70.)
        ref=[donor_at_dose([r for r in historical if r["study"]==g],"Cisplatin",boundary) for g in groups]
        for hour in (24,48,72):
            prefix=past(c["times"],c["values"],hour)
            pred,_=forecast(prefix,hour,ref,bank)
            matched=[match_potency(prefix,dose,hour,branch) for branch in groups.values()]
            pred["potency_and_lag"]=float(np.mean([v[0] for v in matched]))
            pred["potency_lag_trend16"]=(pred["potency_and_lag"]+pred["trend16"])/2
            output.append(dict(study=c["study"],drug="Cisplatin",well=c["well"],dose=dose,origin=hour,
                               pred=pred,effective=matched,boundary=bool(dose!=boundary)))
    return {"rows":output}


def score(raw,frozen):
    curves={(r["study"],r["dose"]):r for r in source(raw)}
    for r in frozen["rows"]:
        c=curves[r["study"],r["dose"]]
        logs=observed(c["times"],np.log2(c["values"]+1),np.array([r["origin"],r["origin"]+24]))
        r["truth"]=float(np.diff(logs)[0])
        start=float(np.exp2(logs[0])-1)
        r["sharp_threshold"]=float(np.log2((.7*start+1)/(start+1))) if start>0 else None
    scores={}
    for h in (24,48,72):
        panel=[r for r in frozen["rows"] if r["origin"]==h]
        for r in panel:
            others=sorted((v for v in panel if v["study"]==r["study"] and v["dose"]!=r["dose"]),key=lambda v:v["dose"])
            x=np.log([v["dose"] for v in others])
            def interp(get):
                return float(np.interp(np.log(r["dose"]),x,[get(v) for v in others]))
            r["pred"]["neighbor_dose"]=interp(lambda v:v["truth"])
            r["pred"]["neighbor_donor_residual"]=r["pred"]["donor_rate"]+interp(lambda v:v["truth"]-v["pred"]["donor_rate"])
            peers=[v["truth"] for v in panel if v["study"]!=r["study"] and abs(np.log(v["dose"]/r["dose"]))<.005]
            if peers:
                r["pred"]["other_line_same_dose"]=float(np.mean(peers))
                r["pred"]["neighbor_other_line_mean"]=(r["pred"]["neighbor_dose"]+r["pred"]["other_line_same_dose"])/2
        matched=[r for r in panel if "other_line_same_dose" in r["pred"]]
        scores[h]={"all":summarize(panel),"matched":summarize(matched),
                   "by_line":{line:summarize([r for r in panel if r["study"]==line]) for line in sorted(set(r["study"] for r in panel))}}
    return {"metrics":scores,"rows":frozen["rows"]}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["freeze","score"]);cli.add_argument("raw",type=Path)
    cli.add_argument("output",type=Path);cli.add_argument("--frozen",type=Path)
    args=cli.parse_args()
    if args.stage=="score" and not args.frozen:cli.error("A frozen forecast is required")
    save(args.output,freeze(args.raw) if args.stage=="freeze" else
         dict(**score(args.raw,load(args.frozen)),forecast_sha256=digest(args.frozen)))

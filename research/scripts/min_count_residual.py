"""Project held field counts using the most recent signed out-of-well forecast error."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from math import log2, sqrt
from pathlib import Path
from statistics import mean

CLOCKS=(9,15,21,27,33,39,45)
WIDTH={"Min":2,"Clemson":1}
WELLS={"Min":4,"Clemson":7}


def density(donors, initial, entering):
    # Each reference site supplies only the count at the origin and its endpoint.
    x, y=[],[]
    for trajectory in donors:
        for a,b in zip(trajectory[entering],trajectory[entering+1]):
            x.append(log2(a+.5))
            y.append(log2((b+.5)/(a+.5)))
    mx,my=mean(x),mean(y)
    slope=mean((a-mx)*(b-my) for a,b in zip(x,y))/(mean((a-mx)**2 for a in x)+.25**2)
    return [max(0.,(n+.5)*2**(my+slope*(log2(n+.5)-mx))-.5) for n in initial]


def forecast(previous, current, donors):
    """Only held counts from t−6 and t are supplied; donors contain three snapshots."""
    prior_fit=density(donors,previous,0)
    next_fit=density(donors,current,1)
    allowance=len(current)*.5
    n0,n1=sum(previous),sum(current)
    y1,y2=sum(prior_fit),sum(next_fit)
    correction=sqrt((n1+allowance)/(y1+allowance))
    empirical=mean(log2((sum(d[2])+len(d[2])*.5)/(sum(d[1])+len(d[1])*.5)) for d in donors)
    lin=max(0.,2*n1-n0)
    exp=max(0.,(n1+allowance)**2/(n0+allowance)-allowance)
    return {"half_recent_residual":max(0.,(y2+allowance)*correction-allowance),
            "half_site_residual":sum(max(0.,(y+.5)*sqrt((n+.5)/(old+.5))-.5) for n,old,y in zip(current,prior_fit,next_fit)),
            "density":y2, "plain_peers":max(0.,(n1+allowance)*2**empirical-allowance), "persistence":n1,
            "recent_linear":lin,"recent_exponential":exp,"density_linear_mean":.5*(y2+lin),
            "density_exponential_geometric":max(0.,sqrt((y2+allowance)*(exp+allowance))-allowance)}


def load_panels(ledger):
    grouped={lab:defaultdict(list) for lab in WELLS}
    for key,curve in sorted(ledger["curves"].items()):
        lab,well,site,condition=key.split("|")
        if lab not in WELLS:
            continue
        snapshots=dict(zip(curve["hours"],curve["counts"]))
        if len(snapshots)!=len(curve["hours"]) or any(t not in snapshots for h in CLOCKS for t in (h-6,h,h+6)):
            raise ValueError("Missing, duplicated, or irregular acquisition at one of the requested times")
        grouped[lab][well].append(snapshots)
    for lab,groups in grouped.items():
        if len(groups)!=WELLS[lab] or any(len(s)!=WIDTH[lab] for s in groups.values()):
            raise ValueError("Physical well/site membership differs from source")
    return grouped


def predict_panel(wells, clocks):
    predictions={}
    for held,sites in sorted(wells.items()):
        for h in clocks:
            donors=[tuple([s[t] for s in ref] for t in (h-6,h,h+6)) for name,ref in sorted(wells.items()) if name!=held]
            predictions[f"{held}|{h}"]=forecast([s[h-6] for s in sites],[s[h] for s in sites],donors)
    return predictions


def metrics(rows):
    target="half_recent_residual"
    out={}
    for m in rows[0]["forecast"]:
        errors=[r["forecast"][m]-r["truth"] for r in rows]
        compared=[abs(e)-abs(r["forecast"][target]-r["truth"]) for e,r in zip(errors,rows)]
        out[m]={"MAE":mean(map(abs,errors)), "log2_MAE":mean(abs(log2((r["forecast"][m]+.5)/(r["truth"]+.5))) for r in rows),
                "bias":mean(errors), "corrected_wins_against":sum(e>1e-10 for e in compared),
                "corrected_ties_against":sum(abs(e)<=1e-10 for e in compared), "total":len(rows)}
    return out


def evaluate(wells, forecasts, clocks):
    # Outcomes are read only after all donor and prefix predictions are fixed.
    rows=[{"well":well,"origin":h,"truth":sum(s[h+6] for s in sites), "forecast":forecasts[f"{well}|{h}"]}
          for well,sites in sorted(wells.items()) for h in clocks]
    return {"overall":metrics(rows),"by_well":{well:metrics([r for r in rows if r["well"]==well]) for well in wells},
            "by_clock":{str(h):metrics([r for r in rows if r["origin"]==h]) for h in clocks}, "rows":rows}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("ledger","output"):
        cli.add_argument(key,type=Path)
    a=cli.parse_args()
    with gzip.open(a.ledger,"rt") as f:
        panel=load_panels(json.load(f))
    output={"source_sha256":sha256(a.ledger.read_bytes()).hexdigest(),"clocks":CLOCKS,
            "studies":{lab:evaluate(wells,predict_panel(wells,CLOCKS),CLOCKS) for lab,wells in panel.items()}}
    a.output.write_text(json.dumps(output,sort_keys=True,separators=(",",":"))+"\n")

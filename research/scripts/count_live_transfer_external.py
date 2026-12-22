"""Apply Stanford-trained live-only decline classifiers in a third laboratory."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import isotonic_regression

from count_external_onset_breast import source as breast_source
from count_external_onset_cisplatin import source as cisplatin_source
from count_external_onset_source import ector, gutu
from count_live_transfer import aliases, history, load, match_name, save
from count_live_transfer_challenge import calibrated_logit, summarize

SYNONYMS={"5FU":("5-Fluorouracil","Fluorouracil"), "Doxorubicin":("Adriamycin","Doxorubicin"),
          "Cisplatin":("Cisplatin","Cisplatinum")}


def slopes(training, held):
    z,zz=[np.array([np.diff(np.log2(np.asarray(r["live"])[::2]+1)) for r in records]) for records in (training,held)]
    y=np.array([r["event"] for r in training])
    p={"three_slopes":calibrated_logit(z,y,zz),"prevalence":np.full(len(zz),(y.sum()+.5)/(len(y)+1))}
    for j,hour in enumerate((8,16,24),1):
        x=z[:,-j:].sum(1);xx=zz[:,-j:].sum(1)
        p[f"slope{hour}"]=calibrated_logit(x[:,None],y,xx[:,None])
        if hour==16:
            xs,indices,n=np.unique(x,return_inverse=True,return_counts=True)
            model=isotonic_regression(np.bincount(indices,weights=y)/n,weights=n,increasing=False)
            p["monotone_slope16"]=np.interp(xx,xs,model.x)
    for i,r in enumerate(held):
        r["p"]={k:float(v[i]) for k,v in p.items()}


def curves(raw):
    return [("Gutu",gutu(raw,0)),("Ector_2024",ector(raw)),
            ("Ector_2021",cisplatin_source(raw)),("Ector_breast",breast_source(raw))]


def schema(curve,clock):
    t=curve["times"];x=curve["values"]
    # No receiving vehicle is required for these classifiers.
    origin,live,_=history(t,x,x,clock)
    if origin+24 > t[-1] or live[-1]<=0:
        return None
    return dict(study=curve["study"],drug=curve["drug"],dose=curve["dose"],well=curve["well"],
                live=live.tolist(),origin=origin,end_clock=origin+24)


def score(raw,bank):
    groups=curves(raw)
    out={}
    for clock in (36,60):
        rows=[]
        for source,records in groups:
            for c in records:
                r=schema(c,clock)
                if r is not None:
                    rows.append(dict(r,source=source))
        drugs={r["drug"] for r in rows}
        donors=bank["landmarks"][str(clock)]
        refs=aliases({r["name"] for r in donors})
        blocked={match_name(n,refs) for d in drugs for n in set(SYNONYMS.get(d,()))|{d}}
        train=[r for r in donors if r["name"] not in blocked]
        slopes(train,rows)
        # Target outcomes enter only after every Stanford probability is generated.
        actual={(src,c["study"],c["drug"],c["dose"],c["well"]):c for src,series in groups for c in series}
        count=defaultdict(lambda:defaultdict(list))
        for r in rows:
            c=actual[r["source"],r["study"],r["drug"],r["dose"],r["well"]]
            end=float(np.interp(r["end_clock"],c["times"],c["values"]))
            r["event"]=bool(end<=.7*r["live"][-1])
            r["observed_end"]=end
            count[r["study"],r["drug"]][r["dose"]].append(r)
        for r in rows:
            panel=count[r["study"],r["drug"]]
            doses=sorted(d for d in panel if d!=r["dose"])
            if not doses or min(doses)<=0 or r["dose"]<=0:
                raise ValueError("Expected multiple positive assay doses")
            r["p"]["other_dose"]=float(np.interp(np.log(r["dose"]),np.log(doses),
                                       [np.mean([s["event"] for s in panel[d]]) for d in doses]))
            peers=[s for s in panel[r["dose"]] if s["well"]!=r["well"]]
            r["peer_p"]=float(np.mean([s["event"] for s in peers])) if peers else None
        def report(part):
            out=summarize(part)
            pairs=[dict(r,p=dict(r["p"],same_dose=r["peer_p"])) for r in part if r["peer_p"] is not None]
            if pairs:
                out["matched_wells"]=summarize(pairs)["all"]
            return out
        out[str(clock)]=dict(excluded_stanford_names=sorted(s for s in blocked if s),rows=rows,
             by_collection={k:report([r for r in rows if r["source"]==k]) for k,_ in groups},
             by_acquisition={k:report([r for r in rows if r["study"]==k]) for k in sorted({r["study"] for r in rows})})
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("raw","bank","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--harvard", type=Path, help="Harvard archives, defaults to the raw input directory")
    a=p.parse_args()
    from count_live_transfer_calibration import calibration
    bank=load(a.bank)
    report=score(a.raw,bank)
    report["calibration"]=calibration(a.harvard or a.raw,a.raw,bank)
    save(a.output,report)

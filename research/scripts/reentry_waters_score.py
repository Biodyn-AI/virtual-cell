"""Compare locked cell-cycle phase forecasts to Waters Figure 1B after EGF release."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image


SEALS={"reentry_recruitment_frozen.json.gz":"1dfca6587c0c82ede97c9d66c241ea2bb4132e22cea8ab2453894024275c1014",
       "reentry_waters_native_frozen.json.gz":"96934751301a60ca78c2593fdcf03ed93fa569497bbf67cef09e10f16730a2eb",
       "reentry_mammary_phases_frozen.json.gz":"ba0744fe3a6d53cbe1fac85dd98816f2a349e7576ba3cc5b49d80851be873221"}
FIGURE_SHA="bfcaee7829fca44fa074b9da4ddfe70464b2b179427c1d0acf0176a1e67f58f5"


def observations(path):
    if sha256(path.read_bytes()).hexdigest()!=FIGURE_SHA:
        raise ValueError("Unexpected embedded Figure 1 PDF image")
    image=np.asarray(Image.open(path).convert("RGB"))[702:1040,180:662]
    hours=np.array([0,1,4,8,12,13,15,18,21,24])
    xs=np.array([102,117,160,220,278,293,323,367,411,455])
    # Panel plots change in percentage points from baseline. Overlap can hide
    # repeated identical centers; record only separately distinguishable means.
    marks={"S":[[307],[275.5],[307],[281.5],[279,299],[237],[184,221],[102,116,160],[17,134.5],[66.5,110,145.5]],
           "G2M":[[307],[307],[307],[307],[304,307],[306],[300,306],[290,307],[240,307],[210,237,246]]}
    convert=lambda y:(307-np.asarray(y))*10/(307-209.5)
    points={k:[convert(v).tolist() for v in values] for k,values in marks.items()}
    # Between markers, measure the center of the published fitted lines to
    # provide a complete, unweighted alternative insensitive to overlapping dots.
    red,green,blue=image.astype(float).transpose(2,0,1)
    masks={"S":(blue>red+45)&(red<100)&(green<100),"G2M":(red>175)&(green<90)&(blue<90)}
    trend={}
    for phase,mask in masks.items():
        vals=[]
        for x in xs:
            samples=[]
            for offset in (-15,-14,-13,-12,-11,11,12,13,14,15):
                xx=x+offset
                if not 103<xx<455 or any(abs(xx-z)<9 for z in xs):
                    continue
                ys=np.flatnonzero(mask[10:309,xx])+10
                if 0<len(ys)<=7:
                    samples.append((offset,np.median(ys)))
            if not samples:
                vals.append(None)
            else:
                a,b=np.array(samples).T
                yy=np.polynomial.polynomial.polyfit(a,b,1)[0] if len(a)>1 else b[0]
                vals.append(float(convert(yy)))
        trend[phase]=vals
    return {"hours":hours.tolist(),"source_y":marks,"points":points,"fitted_lines":trend}


def score(figure,folder):
    records=[]
    for name,token in SEALS.items():
        p=folder/name
        if sha256(p.read_bytes()).hexdigest()!=token:
            raise ValueError("Forecast identity changed: "+name)
        records.append(json.loads(gzip.decompress(p.read_bytes())))
    full,matched,alternate=records
    obs=observations(figure)
    t=obs["hours"]
    groups={k.split("/")[1]+"/SCTrack":v for k,v in full["phase"].items() if k.startswith("MCF10A/")}
    groups.update({"waters/"+k+"/SCTrack":v["counts"] for k,v in matched["projection"].items()})
    groups.update({k+"/PCNA":v for k,v in alternate["phase"].items()})
    groups["maintain_initial"]={k:np.zeros(len(full["hours"])) for k in ("S","G2M")}
    groups["fixed_10pp_change"]={k:np.r_[0.,np.full(len(full["hours"])-1,10.)] for k in ("S","G2M")}
    output={"observations":obs,"source_sha256":FIGURE_SHA,"seals":SEALS,"scores":{},"phase_predictions":{}}
    for name,curves in groups.items():
        ans,all_pre={},{}
        for key in ("S","G2M"):
            # Absolute phase levels are unavailable in the figure; subtract
            # each model's own time-zero value before comparison to plotted change.
            y=np.interp(t,full["hours"],curves[key])-curves[key][0]
            all_pre[key]=y.tolist()
            target=np.array([np.mean(v) for v in obs["points"][key]])
            fitted=obs["fitted_lines"][key]
            eligible=[i for i,x in enumerate(fitted) if i>0 and x is not None]
            ans[key]=float(np.mean(abs(y[1:]-target[1:])))
            ans[key+"_fit_curve"]=float(np.mean(np.abs(y[eligible]-np.array([fitted[i] for i in eligible]))))
        ans["mean_phase_mae_pp"]=(ans["S"]+ans["G2M"])/2
        output["scores"][name]=ans
        output["phase_predictions"][name]=all_pre
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("figure","results","output"):
        parser.add_argument(k,type=Path)
    a=parser.parse_args()
    a.output.write_text(json.dumps(score(a.figure,a.results),allow_nan=False,sort_keys=True,indent=2)+"\n")

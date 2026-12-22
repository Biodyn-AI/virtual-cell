"""Project an MCF10A count from its observed prefix or matched completed cultures."""
import argparse
import json
from pathlib import Path

import numpy as np

from hms_growth_adaptive import at,prefix
from hms_growth_adaptive_occupancy import density_fit
from hms_growth_adaptive_transfer import pooled_fold,rule


def six_hour_forecast(document,method,origin):
    from min_count_residual import forecast
    methods={"matched":"plain_peers","density":"density","density-recent-error":"half_recent_residual"}
    if method not in methods or not np.isfinite(origin) or origin<6:
        raise ValueError("Six-hour count forecasts use matched, density or density-recent-error and require six hours of history")
    receiving=document["receiving"]
    donors=document.get("donors",{})
    if not receiving or not donors or document["held_id"] in donors:
        raise ValueError("Use distinct completed donors and exclude the held well")
    def snapshot(sites,clock):
        counts=[]
        for curve in sites:
            hours=curve["hours"]
            if len(hours)!=len(curve["counts"]) or hours.count(clock)!=1:
                raise ValueError("Each site requires a single measured count at every requested clock")
            count=curve["counts"][hours.index(clock)]
            if not np.isfinite(count) or count<0:
                raise ValueError("Supply finite nonnegative counts")
            counts.append(count)
        return counts
    if any(len(sites)!=len(receiving) for sites in donors.values()):
        raise ValueError("Match the number of imaged fields in each donor and receiving well")
    # The held well supplies its previous and current snapshots only. Each
    # completed reference well also supplies the next snapshot at the target.
    records=[[snapshot(sites,clock) for clock in (origin-6,origin,origin+6)] for sites in donors.values()]
    estimates=forecast(snapshot(receiving,origin-6),snapshot(receiving,origin),records)
    total=float(estimates[methods[method]])
    return {"origin":origin,"target":origin+6,"method":method,"total_count":total,
            "forecast":total/len(receiving),"fields":len(receiving)}


def predict(document,method,origin,horizon):
    if horizon==6:
        return six_hour_forecast(document,method,origin)
    if method=="density-recent-error":
        raise ValueError("The recent-error correction has been evaluated at the six-hour horizon")
    if horizon not in (12,24) or not 12<=origin<=72 or (method=="harvard-clock" and origin<24):
        raise ValueError("Use an evaluated origin and a 12 or 24 h horizon")
    receiving=document["receiving"]
    donors=document.get("donors",{})
    if not receiving or (method in ("matched","density","density-history") and (not donors or document["held_id"] in donors)):
        raise ValueError("Matched forecasts require distinct donors, excluding the held culture")
    target=origin+horizon
    sites=[]
    for curve in receiving:
        t,c=prefix(curve["hours"],curve["counts"],origin)
        if not len(t) or origin-t[-1]>3.5:
            raise ValueError("No receiving count close to the forecast origin")
        if method in ("density","density-history"):
            records={key:[(at(c,t[-1],True),at(c,target)) for c in curves] for key,curves in donors.items()}
            if not all(v and all(a is not None and b is not None for a,b in v) for v in records.values()):
                raise ValueError("A donor is missing the aligned origin or endpoint")
            x,y,beta=density_fit(records,document["held_id"])
            estimate=max(0.,(c[-1]+.5)*2**(y+beta*(np.log2(c[-1]+.5)-x))-.5)
            component="density"
            if method=="density-history":
                local=rule(t,c,origin,[target])["history_selected"][0]
                estimate=np.sqrt((estimate+.5)*(local+.5))-.5
                component=method
        elif method=="matched":
            folds=[pooled_fold(curves,t[-1],target) for curves in donors.values()]
            if None in folds:
                raise ValueError("A donor is missing the aligned origin or endpoint")
            estimate=max(0.,(c[-1]+.5)*np.exp(np.mean(np.log(folds)))-.5)
            component="pooled_peers"
        else:
            candidates=rule(t,c,origin,[target])
            if method=="harvard-clock":
                component=candidates["clock_method"]
            elif method=="history":
                component="history_selected"
            else:
                raise ValueError("Unknown growth method")
            estimate=candidates[component][0]
        sites.append({"actual_origin":float(t[-1]),"forecast":float(estimate),"component":component})
    return {"origin":origin,"target":target,"method":method,"sites":sites,
            "forecast":float(np.mean([r["forecast"] for r in sites]))}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method",choices=("harvard-clock","history","matched","density","density-history","density-recent-error"),required=True)
    parser.add_argument("--origin",type=float,required=True)
    parser.add_argument("--horizon",type=int,choices=(6,12,24),required=True)
    parser.add_argument("--input",type=Path,help="JSON with held_id, receiving curves and optional donor curves by donor ID")
    parser.add_argument("--hours",type=float,nargs="+")
    parser.add_argument("--counts",type=float,nargs="+")
    a=parser.parse_args()
    if a.input:
        doc=json.loads(a.input.read_text())
    elif a.hours and a.counts and len(a.hours)==len(a.counts):
        doc={"held_id":"receiving","receiving":[{"hours":a.hours,"counts":a.counts}]}
    else:
        parser.error("Supply --input or equal-length --hours and --counts")
    try:
        print(json.dumps(predict(doc,a.method,a.origin,a.horizon),indent=2))
    except ValueError as error:
        parser.error(str(error))

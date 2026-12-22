"""Forecast held counts by calibrating a prefix-only growth forecast against other cultures."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from hms_growth_adaptive import at,prefix
from hms_growth_adaptive_transfer import rule
from hms_vehicle_growth_data import digest
from lineage_clock import load,save
from min_sorted_growth import supported_count

CLOCKS=(24,27,39,48,51,63)
METHODS=("history_selected","protocol_clock","recent_linear","recent_capped")


def coefficient(groups,held):
    """Estimate one shrinkage weight using only within-condition differences in donor cultures."""
    by_drug=defaultdict(list)
    for condition,records in groups.items():
        pairs=np.array([pair for run,pair in records.items() if run!=held])
        if len(pairs)<2:
            continue
        x,y=(pairs-pairs.mean(axis=0)).T
        by_drug[condition.split("@")[0]].append([np.mean(x*y),np.mean(x*x)])
    if not by_drug:
        return .5
    cov,var=np.mean([np.mean(v,axis=0) for v in by_drug.values()],axis=0)
    return float(np.clip((cov+.5*.125**2)/(var+.125**2),0,1))


def freeze(panel):
    grouped=defaultdict(list)
    for key,c in panel["curves"].items():
        lab,run,site,condition=key.split("|")
        for origin in CLOCKS:
            h=origin+24
            if c["hours"][0]>origin or c["hours"][-1]<h:
                continue
            t,n=prefix(c["hours"],c["counts"],origin)
            if origin-t[-1]>3.5:
                continue
            p=rule(t,n,origin,[h])
            grouped[(lab,run,condition,origin)].append({"key":key,"actual_origin":float(t[-1]),
                "count":float(n[-1]),"pred":{m:float(p[m][0]) for m in METHODS}})
    result={}
    for (lab,run,condition,origin),sites in grouped.items():
        if len(sites)!=(2 if lab in ("Min","Harvard") else 1):
            continue
        anchor=float(np.mean([v["count"] for v in sites]))
        when=float(np.mean([v["actual_origin"] for v in sites]))
        day=24/(origin+24-when)
        x={m:float(day*np.log2((np.mean([v["pred"][m] for v in sites])+.5)/(anchor+.5))) for m in METHODS}
        result["|".join(map(str,(lab,run,condition,origin)))]={"origin":when,"anchor":anchor,"rates":x,"sites":[v["key"] for v in sites]}
    return {"forecasts":result,"source_sha256":panel["source_sha256"]}


def evaluate(panel,frozen):
    if panel["source_sha256"]!=frozen["source_sha256"]:
        raise ValueError("Prepared and frozen input releases disagree")
    observations=defaultdict(lambda:defaultdict(dict))
    truths={}
    for key,f in frozen["forecasts"].items():
        lab,run,condition,origin=key.split("|")
        h=int(origin)+24
        values=[]
        for site in f["sites"]:
            c=panel["curves"][site]
            v=supported_count(np.array(c["hours"]),c["counts"],h) if lab=="Min_sorted" else at(c,h)
            if v is not None:
                values.append(v)
        if len(values)!=len(f["sites"]):
            continue
        truth=float(np.mean(values))
        y=float(24*np.log2((truth+.5)/(f["anchor"]+.5))/(h-f["origin"]))
        observations[lab,origin][condition][run]=(f["rates"]["history_selected"],y)
        truths[key]=truth
    outcomes={};groups=defaultdict(list);weights={}
    for key,truth in truths.items():
        lab,run,condition,origin=key.split("|")
        f=frozen["forecasts"][key]
        records=observations[lab,origin]
        # Training excludes every sample of the held well or recording, even from other doses.
        peers={w:pair for w,pair in records[condition].items() if w!=run}
        if not peers:
            continue
        weight_key="|".join((lab,run,origin))
        if weight_key not in weights:
            weights[weight_key]=coefficient(records,run)
        beta=weights[weight_key]
        mx,my=np.mean(list(peers.values()),axis=0)
        local=f["rates"]["history_selected"]
        rates={**f["rates"],"donor":my,"equal_log_blend":.5*(my+local),"full_calibration":my+local-mx,
               "half_calibration":my+.5*(local-mx),"trained_calibration":my+beta*(local-mx)}
        lag=int(origin)+24-f["origin"]
        pred={m:max(0.,float((f["anchor"]+.5)*2**(r*lag/24)-.5)) for m,r in rates.items()}
        signed={m:float(np.log2((v+.5)/(truth+.5))) for m,v in pred.items()}
        outcomes[key]={"truth":truth,"predictions":pred,"signed_log2":signed,"donors":sorted(peers),"coefficient":beta}
        condition_group="treated" if "@" in condition else condition
        groups["|".join((lab,condition_group,origin))].append((run,condition.split("@")[0],signed))
    summary={}
    for group,rows in groups.items():
        methods={}
        for m in rows[0][2]:
            byrun=defaultdict(lambda:defaultdict(list))
            for run,drug,signed in rows:
                byrun[run][drug].append(abs(signed[m]))
            errors={run:float(np.mean([np.mean(v) for v in d.values()])) for run,d in byrun.items()}
            methods[m]={"log2_mae":float(np.mean(list(errors.values()))),"by_run":errors,"n":len(rows)}
        summary[group]=methods
    return {"summary":summary,"outcomes":outcomes,"weights":weights}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","score"))
    p.add_argument("panel",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--frozen",type=Path)
    args=p.parse_args()
    if args.stage=="freeze":
        output=freeze(load(args.panel))
    else:
        if not args.frozen:
            p.error("score requires --frozen")
        output=evaluate(load(args.panel),load(args.frozen))
        output["frozen_sha256"]=digest(args.frozen)
    save(args.out,output)

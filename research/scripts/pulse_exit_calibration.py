"""Use an independently forecast population exit fraction to calibrate single-cell risks."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from cdk2_exit_benchmark import measure
from cdk2_exit_source import pulse
from lineage_clock import load,save
from rb_independent_division import digest
from rb_inheritance_transfer import equal_weights
from rb_lineage_division import coefficients

CLOCKS=(0,2,4,6)
MODES=("level","two_windows","history")
POPULATION_SHA="02e0332ee4793814ef4add86c5dc074e3ad8dc137c16a065d5450ee9ab11f71c"


def offset(log_odds,target):
    if not 0<target<1 or len(log_odds)==0 or not np.isfinite(log_odds).all():
        raise ValueError("Expected a nonempty finite cohort and an interior target probability")
    return float(brentq(lambda b:expit(log_odds+b).mean()-target,-60-np.max(log_odds),60-np.min(log_odds)))


def features(rows,mode):
    duration=np.array([r["duration"] for r in rows])
    current=np.clip([r["cdk2"] for r in rows],0,2.5)
    cols=[np.ones(len(rows)),duration==2,duration==4,duration==6,current,np.maximum(current-.7,0),np.maximum(current-1.2,0)]
    if mode in ("two_windows","history"):
        change=current-np.clip([r["prior_cdk2"] for r in rows],0,2.5)
        cols.extend([change,np.maximum(-change,0)])
    if mode=="history":
        cols.extend([[r[k] for r in rows] for k in ("drop","high_fraction","falling","coverage")])
    return np.column_stack(cols)


def groups(hu,thymidine):
    return {"HU":pulse(hu,11,CLOCKS),"thymidine":pulse(thymidine,19,CLOCKS)}


def freeze(source,early):
    if early["base_sha256"]!=POPULATION_SHA:
        raise ValueError("Unrecognized population clock calibration")
    models={}
    for held in source:
        donor=next(v for k,v in source.items() if k!=held)
        models[held]={}
        for h in CLOCKS:
            rows=[r for r in donor if r["hour"]==h]
            fitted={}
            for mode in MODES:
                x=features(rows,mode)
                y=np.array([r["exit"] for r in rows])
                beta=coefficients(x,y,equal_weights(rows),False)
                log_odds=x@beta
                params={}
                for length in (4,6):
                    index=np.array([r["duration"]==length for r in rows])
                    targets=early["methods"][held][str(length)]
                    q=targets["early_duration_logit"]
                    params[str(length)]=dict(target=q,dose=targets["early_dose_logit"],donor_rate=float(y[index].mean()),
                         offset=offset(log_odds[index],q),half_offset=offset(.5*log_odds[index],q))
                fitted[mode]=dict(beta=beta,calibration=params)
            models[held][str(h)]=fitted
    return models


def probabilities(rows,spec,length):
    p={}
    for mode in MODES:
        coef=spec[mode];cal=coef["calibration"][str(length)]
        eta=features(rows,mode)@coef["beta"]
        for name in ("target","dose","donor_rate"):
            p[name]=np.full(len(rows),cal[name])
        p["raw_"+mode]=expit(eta)
        p["prospective_"+mode]=expit(eta+cal["offset"])
        p["prospective_half_"+mode]=expit(.5*eta+cal["half_offset"])
        p["batch_"+mode]=expit(eta+offset(eta,cal["target"]))
        p["batch_half_"+mode]=expit(.5*eta+offset(.5*eta,cal["target"]))
        p["batch_dose_"+mode]=expit(eta+offset(eta,cal["dose"]))
    return p


def predict_batch(models,arm,length,hour,cells):
    """Forecast a representative batch in one of the measured pulse protocols."""
    if arm not in models or length not in (4,6) or hour not in CLOCKS:
        raise ValueError("Supply a studied agent, 4- or 6-hour pulse, and a supported decision time")
    if not isinstance(cells,list) or not cells:
        raise ValueError("Supply a nonempty list of observed cells")
    ids=[r.get("id") for r in cells]
    if not all(isinstance(i,(str,int)) for i in ids) or len(set(ids))!=len(cells):
        raise ValueError("Supply a unique cell ID for every observation")
    for r in cells:
        if not all(isinstance(r.get(k),(int,float)) and np.isfinite(r[k]) and r[k]>0 for k in ("cdk2","prior_cdk2")):
            raise ValueError("Both DHB measurement windows require a finite positive ratio")
    spec=models[arm][str(hour)]["two_windows"]
    eta=features([{**r,"duration":length} for r in cells],"two_windows")@spec["beta"]
    target=spec["calibration"][str(length)]["target"]
    p=expit(eta+offset(eta,target))
    return dict(agent=arm,pulse_hours=length,decision_hours=hour,population_estimate=target,
                endpoint="eventual recorded exit versus mitosis in a selected pulse cohort",
                cells=[dict(id=i,exit_probability=float(v)) for i,v in zip(ids,p)])


def score(source,fits):
    output={}
    for arm,rs in source.items():
        table={}
        for hour in CLOCKS:
            strata={}
            for length in (4,6):
                rows=[r for r in rs if r["hour"]==hour and r["duration"]==length]
                p=probabilities(rows,fits[arm][str(hour)],length)
                y=np.array([r["exit"] for r in rows])
                p["receiver_frequency"]=np.full(len(y),y.mean())
                rng=np.random.default_rng(1171+hour+length)
                indices=rng.integers(len(y),size=(2000,len(y)))
                estimates={}
                for name,prob in p.items():
                    m=measure(y,prob)
                    for reference in ("target","donor_rate"):
                        gain=(p[reference]-y)**2-(prob-y)**2
                        m["gain_vs_"+reference]=np.quantile(gain[indices].mean(axis=1),[.025,.975]).tolist()
                    estimates[name]=m
                strata[str(length)]=estimates
            table[str(hour)]=strata
        output[arm]=table
    return output


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="stage",required=True)
    for name,keys in (("freeze",("hu","thymidine","early","out")),("score",("hu","thymidine","fit","out"))):
        c=sub.add_parser(name)
        for k in keys:c.add_argument(k,type=Path)
        if name=="score":c.add_argument("--sha256",required=True)
    cmd=sub.add_parser("predict")
    cmd.add_argument("fit",type=Path)
    cmd.add_argument("input",type=Path,help="JSON array of cells with id, cdk2 and prior_cdk2")
    cmd.add_argument("--agent",choices=("HU","thymidine"),required=True)
    cmd.add_argument("--pulse-hours",type=int,choices=(4,6),required=True)
    cmd.add_argument("--decision-hours",type=int,choices=CLOCKS,required=True)
    a=cli.parse_args()
    if a.stage=="predict":
        try:
            print(json.dumps(predict_batch(load(a.fit)["models"],a.agent,a.pulse_hours,a.decision_hours,
                                           json.loads(a.input.read_text())),indent=2))
        except (ValueError,TypeError,KeyError) as exc:cli.error(str(exc))
        raise SystemExit(0)
    source=groups(a.hu,a.thymidine)
    if a.stage=="freeze":
        out=dict(models=freeze(source,load(a.early)),early_sha256=digest(a.early))
    else:
        if digest(a.fit)!=a.sha256:cli.error("Incorrect frozen model")
        out=dict(scores=score(source,load(a.fit)["models"]),fit_sha256=a.sha256)
    save(a.out,out)

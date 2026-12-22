"""Evaluate fixed starting-state projections and identically informed empirical baselines."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from reentry_initial_state import INITIAL_LOCK, mixture
from reentry_independent_measurements import frisa, shin, wi38



def observable(phases, endpoint):
    s,g=np.asarray(phases).T
    if endpoint=="S":return 100*s
    if endpoint=="G2M":return 100*g
    if endpoint=="conditional_S":return 100*s/(1-g)
    return 100*(g+(2-float(endpoint))*s)


def inputs(fit,raw):
    cohorts={k:fit["donor_assays"][k] for k in ("Zhou","Giotti")}
    cohorts["Shin"]=shin(raw)
    for k,r in cohorts.items():
        yield k,r["hours"],{a:r[a] for a in ("S","G2M")},np.array([r["S"][0],r["G2M"][0]])/100,True
    for k,a in frisa(raw/"frisa-000.png").items():
        analog=cohorts["Zhou" if "RPE1" in k else "Giotti"]
        proxy=np.array([analog["S"][0],analog["G2M"][0]])/100
        yield k,a["hours"],{"conditional_S":a["S_conditional"]},proxy,False
    d=wi38(raw/"wi38-001.png")
    yield "Sun",d["hours"],{g:[t["percent_above"][g] for t in d["traces"]] for g in ("1.35","1.5","1.65")},d["initial"],True


def panel(fit,name,h,targets,initial,measured_zero):
    grid=np.array(fit["hours"]); times=np.array(h)
    idx=np.searchsorted(grid,times)
    source="Giotti" if name=="Zhou" else "Zhou" if name=="Giotti" else "all"
    bg=fit["initial_cohorts"]
    answer={}
    for endpoint,actual in targets.items():
        a=np.array(actual);mask=times>0
        initial_obs=observable(np.array([initial]),endpoint)[0] if not measured_zero else a[0]
        methods={"starting_state_persistence":np.full(len(h),initial_obs),"arrest":np.zeros(len(h))}
        for study,donor in fit["donor_assays"].items():
            if study==name:
                continue
            dp=np.column_stack((donor["S"],donor["G2M"]))/100
            curve=np.interp(times,donor["hours"],observable(dp,endpoint))
            methods[study+"/direct"]=curve
            # An observation at 12 h cannot serve as the deprived baseline.
            if donor["hours"][0]==0:
                donor_zero=observable(dp,endpoint)[0]
                methods[study+"/shifted"]=np.clip(curve+initial_obs-donor_zero,0,100)
        for model,rec in fit["models"].items():
            counts=np.asarray(rec["counts"])
            original=observable(counts[:,:2]/counts[:,2,None],endpoint)
            methods[model+"/original"]=original[idx]
            methods[model+"/shifted"]=np.clip(original[idx]+initial_obs-original[0],0,100)
            for mode,laws in bg.items():
                for qname,q in (("full",1.),("donor_fit",rec["q"][mode][source])):
                    mixed=mixture(counts,laws,*initial,q)
                    methods[model+"/"+mode+"/"+qname]=observable(mixed,endpoint)[idx]
        def losses(view,rows):
            return {n:{"MAE_pp":float(np.mean(abs(v[view]-a[view]))),"predicted":v[view].tolist()} for n,v in rows.items()}
        block={"observed_percent":a.tolist(),"hours":list(h),"scored_hours":times[mask].tolist(),
               "initial_S_G2M":list(initial),"has_receiving_initial_gates":measured_zero,"model_donor":source,
               "scores":losses(mask,methods)}
        eligible=np.flatnonzero((times>=8)&(times<=12))
        if name=="Sun":eligible=np.flatnonzero(times==6)
        if len(eligible) and eligible[0]<len(times)-1:
            k=int(eligible[0]);late=times>times[k]
            # Fit only to S or to the designated central DNA observable; G2-only
            # receivers use the measured S prefix via the externally supplied terms.
            anchor_key="S" if "S" in targets else ("1.5" if name=="Sun" else "conditional_S")
            anchor=targets[anchor_key][k]
            prefix={"receiving_persistence":np.full(len(h),a[k]),
                    "linear_from_initial":np.clip(initial_obs+(a[k]-initial_obs)*times/times[k],0,100)}
            for key,v in methods.items():
                prefix[key+"/shifted_at_prefix"]=np.clip(v+a[k]-v[k],0,100)
            for model,rec in fit["models"].items():
                counts=np.asarray(rec["counts"])
                for mode,laws in bg.items():
                    def mismatch(q):
                        c=mixture(counts,laws,*initial,q)
                        return abs(observable(c,anchor_key)[idx[k]]-anchor)
                    opt=minimize_scalar(mismatch,bounds=(0,1),method="bounded")
                    q=min((0.,opt.x,1.),key=mismatch)
                    c=mixture(counts,laws,*initial,q)
                    prefix[model+"/"+mode+"/prefix_q"]=observable(c,endpoint)[idx]
            block["prefix"]={"fit_hour":int(times[k]),"later_hours":times[late].tolist(),"scores":losses(late,prefix)}
        if name=="Sun":
            block["late_24_48"]=losses(times>=24,methods)
        answer[endpoint]=block
    return answer


def score(raw,frozen):
    if sha256(frozen.read_bytes()).hexdigest()!=INITIAL_LOCK:raise ValueError("Forecast differs")
    fit=json.loads(gzip.decompress(frozen.read_bytes()))
    output={}
    for k,h,v,initial,zero in inputs(fit,raw):
        output[k]=panel(fit,k,h,v,initial,zero)
        if k.startswith("Frisa"):
            initial_alt=np.array([initial[0]/(1-initial[1]),0.])
            output[k+"_zero_G2_sensitivity"]=panel(fit,k,h,v,initial_alt,False)
    hist=wi38(raw/"wi38-001.png")
    edge_check={}
    for edge in (0,2):
        vals=np.array([r["edge_sensitivity"][edge]["1.5"] for r in hist["traces"]])[1:]
        edge_check[str(edge+1)]={n:float(np.mean(abs(vals-np.asarray(scores["predicted"]))))
                                 for n,scores in output["Sun"]["1.5"]["scores"].items()}
    return {"frozen":INITIAL_LOCK,"comparisons":output,"Sun_histograms":hist,"Sun_fixed_prediction_edge_MAE_pp":edge_check,"Shin_measured_gates":shin(raw),
            "Frisa_markers":frisa(raw/"frisa-000.png")}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for n in ("raw","frozen","output"):
        cli.add_argument(n,type=Path)
    a=cli.parse_args()
    packed=json.dumps(score(a.raw,a.frozen),sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    a.output.write_bytes(gzip.compress(packed,mtime=0))

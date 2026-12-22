"""Transport ligand-dependent recruitment and the Waters responder fraction to MCF10A."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from rb_phase import exchange
from rb_phase_min_drug import read_gz
from reentry_recruitment import LOW,HIGH,activity_time,gamma_cdf,phase_percentages


def native_egf(hours,results,model):
    from fit_erk_rna_response import solve
    from fit_hgf_signal_availability import preparation
    from vhcell.preincubation import add_ligand_bolus
    cell,_,_,sbsha=preparation(1.e-9,1)
    mr=read_gz(results/"rb_phase_min_frozen.json.gz")
    if sbsha!=mr["model_sha256"]:raise ValueError("Original cell model changed")
    full=add_ligand_bolus(cell.species,exchange(cell,cell.initial_state),"E",3.12)
    full=add_ligand_bolus(cell.species,full,"INS",10000/5.808)
    start=solve(cell,full,[0.,2880.],1.e-9).y[:,-1]
    starved=solve(cell,exchange(cell,start),[0.,2880.],1.e-9).y[:,-1]
    fresh=add_ligand_bolus(cell.species,exchange(cell,starved),"E",3.12)
    rb=solve(cell,fresh,hours*60.,1.e-9).y[cell.species.index("pRBpp")]
    donor=np.asarray(mr["curves"]["release"]["pRBpp"])[mr["hours"].index(48):]
    drive=np.maximum(0.,(rb-rb[0])/(donor[-1]-donor[0]))
    threshold=gamma_cdf(activity_time(hours,drive),*model["parameters"]["native_gamma"])
    wait=gamma_cdf(hours,*model["parameters"]["native_gamma/transit_gamma"])
    return threshold, np.convolve(np.diff(np.r_[0,threshold]),wait)[:len(hours)]*HIGH/100


def run(folder):
    f=read_gz(folder/"reentry_recruitment_frozen.json.gz")
    w=read_gz(folder/"reentry_waters_native_frozen.json.gz")
    obs=json.loads((folder/"reentry_waters_scores.json").read_text())["observations"]
    wtimes=np.asarray(obs["hours"])[1:]
    sy,gy=[np.array([np.mean(v) for v in obs["points"][k]])[1:] for k in ("S","G2M")]
    wor=json.loads((folder/"worster_prb_observations.json").read_text())["percent_pRb_positive"]
    responsive=(wor["none"][-1]-wor["none"][0])/(wor["insulin"][-1]-wor["none"][0])
    t=np.arange(0,48.25,.25)
    threshold,cdf=native_egf(t,folder,f)
    mean=np.array([4.04,8.97,6.52,.8]); sd=np.array([1.78,1.63,1.99,6.4/60])
    durations=np.random.default_rng(747).gamma((mean/sd)**2,sd**2/mean,size=(8192,4))
    def get_curve(c):
        return np.interp(t,f["hours"],c)/100
    phases,prb,parameters={},{},{}
    names=["native_gamma","clock_gamma","clock_logistic","fixed_quintic","kim_pchip",
           "old_observer_running_max","direct_APC_PCHIP","direct_APC_logistic","direct_APC_plateau"]
    for name in names:
        full=get_curve(f["apc_entry"]["conventional/"+name])
        calibration=get_curve(w["projection"]["full_prep"]["first_S_entry"]) if name=="native_gamma" else full
        conditions={"full":full,"EGF":cdf if name=="native_gamma" else full}
        def activity(c,a,delay):
            return phase_percentages(t,a*np.interp(t-delay,t,c,left=0.),durations)
        def residual(p):
            v=activity(calibration,*p)
            return np.r_[np.interp(wtimes,t,v["S"])-sy,np.interp(wtimes,t,v["G2M"])-gy]
        both=least_squares(residual,[.45,2.],bounds=([.01,0],[1.,20.]))
        amp=least_squares(lambda p:residual([p[0],0.]),[.45],bounds=([.01],[1.]))
        parameters[name]={"eligibility_and_delay":both.x.tolist(),"eligibility_only":float(amp.x[0])}
        for arm,raw in conditions.items():
            adjustments={"unadjusted":(1.,0.)}
            if arm=="EGF":
                adjustments.update(worster=(responsive,0.),waters_eligible=(amp.x[0],0.),waters_both=both.x)
            for mode,(eligible,wait) in adjustments.items():
                pct=activity(raw,eligible,wait)
                pct["EdU15"]=.5*(pct["S"]+pct["S_pulse_30m"])
                phases["/".join((name,arm,mode))]={k:v[::2].tolist() for k,v in pct.items()}
            if "conventional/"+name in f["pRB"]:
                raw_rb=(np.interp(t,f["hours"],f["pRB"]["conventional/"+name])-LOW)/(HIGH-LOW)
                if name=="native_gamma" and arm=="EGF":
                    raw_rb=threshold
                for mode,(eligible,wait) in adjustments.items():
                    v=LOW+(HIGH-LOW)*eligible*np.interp(t-wait,t,raw_rb,left=0.)
                    prb["/".join((name,arm,mode))]=v[::2].tolist()
    study={k:float(np.interp(20,wtimes,v)) for k,v in (("S",sy),("G2M",gy))}
    study["G1"]=100-study["S"]-study["G2M"]
    files=[folder/n for n in ("reentry_recruitment_frozen.json.gz","reentry_waters_native_frozen.json.gz","reentry_waters_scores.json","worster_prb_observations.json")]
    return {"hours":t[::2].tolist(),"pRB":prb,"phase":phases,"waters_fits":parameters,"worster_eligible_fraction":responsive,
            "waters_direct_20h_phase":study,"worster_pRB":{"EGF":wor["none"][-1],"full":wor["insulin"][-1]},
            "primary_EGF_pRB":"native_gamma/EGF/worster","primary_EGF_phases":"native_gamma/EGF/waters_both",
            "source_sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in [*files,Path(__file__)]}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_bytes(gzip.compress(json.dumps(run(a.results),sort_keys=True,allow_nan=False).encode(),mtime=0))

"""Predict late short-pulse labeling with dose-dependent daughter recruitment."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from rb_phase import exchange
from rb_phase_min_drug import read_gz
from reentry_recruitment import HIGH, activity_time, gamma_cdf


DOSES=(.001,.01,.1,1.,10.,20.)


def labeling(hours,cumulative,stages,daughter_probability):
    """Propagate first and subsequent S entries and count cells retaining a short label."""
    n=len(hours)
    dt=hours[1]-hours[0]
    g,s,g2,m=np.maximum(1,np.rint(np.asarray(stages)/dt)).astype(int).T
    def mass(x):
        return np.bincount(x,minlength=n)[:n]/len(x)
    duration=s+g2+m
    div=mass(duration)
    cycle=mass(duration+g)
    entries=np.diff(np.r_[0.,cumulative]).clip(0)
    for i in range(n-1):
        entries[i+1:]+=2*entries[i]*cycle[1:n-i]*daughter_probability[i+1:]
    population=1+np.cumsum(np.convolve(entries,div)[:n])
    answer={"population_fold":population}
    for pulse in (0,.25,.5,1,4,8):
        end=s+round(pulse/dt)
        survival=1-np.cumsum(mass(end))
        # A label retained by a cell that divides is inherited by its two daughters.
        # Only divisions before S+pulse qualify; this term vanishes for short pulses.
        born=duration<end
        twice=np.zeros(n)
        if np.any(born):
            twice=np.cumsum(np.bincount(duration[born],minlength=n)[:n]-np.bincount(end[born],minlength=n)[:n])/len(g)
        value=100*np.convolve(entries,survival+twice)[:n]/population
        answer["pulse_"+str(pulse)]=np.clip(value,0,100)
    return answer


def native_set(t,model,folder):
    from fit_erk_rna_response import solve
    from fit_hgf_signal_availability import preparation
    from vhcell.preincubation import add_ligand_bolus
    cell,_,_,fp=preparation(1.e-9,1)
    mr=read_gz(folder/"rb_phase_min_frozen.json.gz")
    assert fp==mr["model_sha256"]
    ref=np.asarray(mr["curves"]["release"]["pRBpp"])[mr["hours"].index(48):]
    initial=add_ligand_bolus(cell.species,exchange(cell,cell.initial_state),"E",3.12)
    initial=add_ligand_bolus(cell.species,initial,"INS",10000/5.808)
    prep=solve(cell,initial,[0.,1440.],1.e-9).y[:,-1]
    deprived=solve(cell,exchange(cell,prep),[0.,1440.],1.e-9).y[:,-1]
    wait=gamma_cdf(t,*model["parameters"]["native_gamma/transit_gamma"])
    cdfs={}
    for d in DOSES:
        st=add_ligand_bolus(cell.species,exchange(cell,deprived),"E",3.12*d/20)
        vals=solve(cell,st,t*60,1.e-9).y[cell.species.index("pRBpp")]
        signal=np.maximum(0.,(vals-vals[0])/(ref[-1]-ref[0]))
        recruit=gamma_cdf(activity_time(t,signal),*model["parameters"]["native_gamma"])
        cdfs[d]=np.convolve(np.diff(np.r_[0.,recruit]),wait)[:len(t)]*HIGH/100
    return cdfs


def run(folder):
    f=read_gz(folder/"reentry_recruitment_frozen.json.gz")
    kob=read_gz(folder/"reentry_koberlin_frozen.json.gz")
    seen=json.loads((folder/"reentry_koberlin_scores.json").read_text())["mean_percent"]["EdU_EGF"]
    w=json.loads((folder/"worster_prb_observations.json").read_text())
    dose=np.array(w["doses_pg_ml"])/1000
    pb=np.array(w["percent_pRb_positive"]["none"])
    def dose_gain(x):
        return np.interp(x,dose,(pb-pb[0])/(pb[-1]-pb[0]))
    t=np.arange(0.,72.25,.25)
    mean=np.array([4.04,8.97,6.52,.8]);sd=np.array([1.78,1.63,1.99,6.4/60])
    phases=np.random.default_rng(747).gamma((mean/sd)**2,sd**2/mean,size=(4096,4))
    new=native_set(t,f,folder)
    out,calibration={},{}
    names=["native_gamma","clock_logistic","kim_pchip","fixed_quintic","old_observer_running_max"]
    for name in names:
        high=kob["phase"][name+"/EGF/unadjusted"]
        first=1-np.array(high["population_fold"])*(1-np.array(high["cumulative_label"])/100)
        first=np.interp(t,kob["hours"],first)
        def diff(amp):
            v=labeling(t,amp*first,phases,np.ones(len(t)))["pulse_0.25"]
            return (np.interp(20,t,v)-seen)**2
        calibrated=minimize_scalar(diff,bounds=(.001,1.),method="bounded").x
        calibration[name]=float(calibrated)
        clock=np.interp(t,f["hours"],f["apc_entry"]["conventional/"+name])/100
        for d in DOSES:
            initial=new[d] if name=="native_gamma" else clock*dose_gain(d)
            effective=d*10**(-2*t/72)
            for kind,prob in {"all_daughters":np.ones(len(t)),"dose_daughters":np.ones(len(t))*.75*dose_gain(d),
                              "depleting_daughters":.75*dose_gain(effective),
                              "spatial_10x_interior":.75*dose_gain(effective/10)}.items():
                scale=calibrated*(dose_gain(d/10)/max(dose_gain(d),1e-8) if kind=="spatial_10x_interior" else 1.)
                v=labeling(t,np.clip(scale*initial,0,1),phases,prob)
                out[f"{name}/{d}/{kind}"]={k:z[::2].tolist() for k,z in v.items()}
    return {"hours":t[::2].tolist(),"predictions":out,"calibration_at_20h":calibration,
            "primary_model":"native_gamma","primary_daughters":"dose_daughters",
            "flat_donor":seen,"dose_scaled_flat":{d:seen*dose_gain(d) for d in DOSES},
            "sources":{p.name:sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*[folder/n for n in
                ("reentry_recruitment_frozen.json.gz","reentry_koberlin_frozen.json.gz","reentry_koberlin_scores.json","worster_prb_observations.json")]]}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path);parser.add_argument("output",type=Path)
    a=parser.parse_args()
    a.output.write_bytes(gzip.compress(json.dumps(run(a.folder),sort_keys=True,allow_nan=False).encode(),mtime=0))

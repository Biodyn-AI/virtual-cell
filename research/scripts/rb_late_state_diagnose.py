"""Identify the best possible mixture of measured untreated and MEK-arrested reference cells."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from lineage_clock import load,save
from rb_independent_division import digest
from rb_late_state import cdf, distribution, features, gate, mixed, quantiles, read_harvard, reference_level, source_wells


def minimax_weight(treated, low, high):
    # Each row expresses |F_low + w*(F_high-F_low) - F_drug| <= error.
    x=quantiles(mixed(low,high,.5), np.arange(1,100)/100)
    impact=cdf(high,x)-cdf(low,x)
    value=cdf(treated,x)-cdf(low,x)
    constraints=np.stack((np.r_[impact,-impact], -np.ones(2*len(x))),axis=1)
    fit=linprog([0.,1.],A_ub=constraints,b_ub=np.r_[value,-value],bounds=[(0,1),(0,1)],method="highs")
    if not fit.success:
        raise ValueError("No feasible two-state CDF projection")
    return {"weight":float(fit.x[0]),"min_max_error_pp":100*max(0.,float(fit.x[1]))}


def diagnose(raw, model):
    hms=read_harvard(raw,48,{"DMSO","Trametinib","Palbociclib"})
    highest=max(d for name,d in hms if name=="Trametinib")
    reports={}
    for place, record in model["sites"].items():
        control_wells=hms["DMSO",0.] if place=="Harvard" else source_wells(raw,place,"vehicle")
        low_wells=hms["Trametinib",highest] if place=="Harvard" else source_wells(raw,place,"MEKi")
        high,low=distribution(control_wells),distribution(low_wells)
        cutoff,level=gate(high),reference_level(control_wells)
        h,l=features(high,cutoff,level),features(low,cutoff,level)
        by_dose={}
        for tag, pre in record["weights"].items():
            wells=hms["Palbociclib",float(tag)] if place=="Harvard" else source_wells(raw,place,"palbo")
            measured=distribution(wells)
            target=features(measured,cutoff,level)
            optimal=minimax_weight(measured,low,high)
            estimated=(target["high"]-l["high"])/(h["high"]-l["high"])
            by_dose[tag]={"observed":target,"native_weight":pre["native"],"minimax":optimal,
                          "weight_from_observed_gate":float(estimated),
                          "predicted_high":float(l["high"]+pre["native"]*(h["high"]-l["high"]))}
        reports[place]={"vehicle":h,"arrested":l,"doses":by_dose}
    return reports


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("raw","model","output"):
        cli.add_argument(k,type=Path)
    a=cli.parse_args()
    save(a.output,{"model_sha256":digest(a.model),"diagnosis":diagnose(a.raw,load(a.model))})

"""Evaluate phase-aware one-hour forecasts across MCF10A and held RPE1."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from lineage_clock import load,save
from rb_independent_division import digest
from rb_response_acute_score import ACUTE_SHA,FIGURES,histogram
from rb_response_predict import acute_estimate
from rb_response_score import FIT_SHA


def score(figure,acute_path,calibration):
    if digest(figure)!=FIGURES[0] or digest(acute_path)!=ACUTE_SHA or digest(calibration)!=FIT_SHA:
        raise ValueError("Unexpected phase panel or frozen model")
    with Image.open(figure) as im:
        image=np.asarray(im.convert("RGB"))
    acute,fit=load(acute_path),load(calibration)
    output={}
    for tol in (25,40,60):
        rows={}
        for line,y0,y1,cap in (("MCF10A",1229,1392,3.),("RPE1",1449,1610,2.8)):
            samples={}
            for phase,x0,x1 in (("G1",322,589),("S",657,925),("G2",998,1265)):
                box=(x0,y0,x1,y1)
                samples[phase]={arm:histogram(image,box,0,color,cap,tol,include_low=(phase=="G1" and arm=="vehicle"))
                                for arm,color in (("vehicle",1),("palbociclib",2))}
            low=samples["G1"]["vehicle"]["dim_over_all"]
            for phase,r in samples.items():
                ctrl,drug=r["vehicle"],r["palbociclib"]
                r["observed"]=float(np.log2(drug["visible"]/ctrl["visible"]))
                r["bounds"]=[float(np.log2(drug["low"]/ctrl["high"])),float(np.log2(drug["high"]/ctrl["low"]))]
                r["predictions"]={"no_change":0.}
                for method in ("native_nominal","native_floor","native_scale","hill","unit_hill","occupancy","interpolation"):
                    raw=acute_estimate(acute,fit,method,"G1",None)
                    r["predictions"][method]=raw
                    r["predictions"][method+"_phase"]=acute_estimate(acute,fit,method,phase,None)
                    r["predictions"][method+"_phase_low"]=acute_estimate(acute,fit,method,phase,low)
                r["predictions"]["complete_low_state"]=acute_estimate(acute,fit,"complete_low_state",phase,low)
                if line=="RPE1":
                    r["predictions"]["MCF10A_phase_transfer"]=rows["MCF10A"]["samples"][phase]["observed"]
                r["abs_error"]={m:abs(v-r["observed"]) for m,v in r["predictions"].items()}
            methods=samples["G1"]["predictions"]
            mae={m:float(np.mean([v["abs_error"][m] for v in samples.values()])) for m in methods}
            # Rigorous triangle distances over the possible plotted-median interval
            # need no independence assumption across phases.
            max_mae={m:float(np.mean([max(abs(v["predictions"][m]-b) for b in v["bounds"]) for v in samples.values()])) for m in methods}
            rows[line]=dict(samples=samples,phase_macro_mae=mae,maximum_mae_in_clipping_bounds=max_mae)
        output[str(tol)]=rows
    return dict(forecast_sha256=ACUTE_SHA,fig4_sha256=FIGURES[0],panel=output)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("figure","acute","calibration","out"):
        cli.add_argument(key,type=Path)
    a=cli.parse_args()
    save(a.out,score(a.figure,a.acute,a.calibration))

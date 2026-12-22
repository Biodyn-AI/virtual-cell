"""Score held 48/72 h mammary-cluster BrdU percentages with matched count baselines."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

LOCK="f3f38fb5f28d372deaaa56c1a06dce194dbbbb106a3483a390dd9fbfd4396d9a"
RAW={"contact-figure1.png":"b148b6b256c20471fd1bd00080836ae6abc174908bcf2506fe420ced8f09823d",
     "contact-figureS1.png":"765fce31d0850745e925650dc1cc8c1492b7016ab780af80c02cce561c259429"}


def observed():
    # Full-resolution bar/axis coordinates on the paper's embedded figure and
    # the dissertation's repeated Fig S1, s.e.m. caps excluded. Each location
    # has three clock values. The printed percentage axes are linear.
    axes={.1:(250.5,62.,40.),1.:(511.5,323.5,60.),10.:(476.,338.,60.)}
    tops={.1:([95.5,193.,234.5],[107.5,235.5,240.5]),
          1.:([376.5,352.5,408.5],[375.5,351.5,451.5]),
          10.:([404.,377.,394.],[395.,368.,379.])}
    out={}
    for d,(base,high,percent) in axes.items():
        out[d]={p:((base-np.asarray(rows))*percent/(base-high)).tolist() for p,rows in zip(("peripheral","interior"),tops[d])}
    # Fig1C plotted EGF molecules/cell; only within-dose relative change
    # converts this to a nominal-equivalent concentration in the conditional tier.
    y={.1:[136.,189.,229.,242.],1.:[89.,129.,170.,209.],10.:[40.,62.,74.,117.]}
    exposure={d:(10**((v[0]-np.asarray(v))/46.8)).tolist() for d,v in y.items()}
    return out,exposure


def evaluate(folder,sealed):
    if sha256(sealed.read_bytes()).hexdigest()!=LOCK:
        raise ValueError("Unexpected forecast")
    for name,expected in RAW.items():
        if sha256((folder/name).read_bytes()).hexdigest()!=expected:
            raise ValueError("Unexpected published figure")
    fit=json.loads(gzip.decompress(sealed.read_bytes()))
    y,egf=observed()
    timestamps=np.array([24.,48.,72.])
    models=sorted({k.split("/")[0] for k in fit["predictions"]})
    doses=sorted(float(k) for k in fit["dose_scaled_flat"])
    rules=["dose_daughters","all_daughters","depleting_daughters","spatial_10x_interior"]
    score,trajectories={},{}
    for pulse in ("0","0.25","0.5","1","4","8"):
        output={}
        for dose,locations in y.items():
            for place,truth in locations.items():
                arm=f"{dose}/{place}"
                targets=np.asarray(truth)
                out={"donor_20h":np.full(3,fit["flat_donor"]),
                     "dose_scaled_donor_20h":np.full(3,fit["dose_scaled_flat"][str(dose)]),
                     "no_label":np.zeros(3),"24h/persistence":np.full(3,targets[0])}
                for name in models:
                    for mode in rules:
                        use="depleting_daughters" if mode=="spatial_10x_interior" and place=="peripheral" else mode
                        line=fit["predictions"][f"{name}/{dose}/{use}"]["pulse_"+pulse]
                        out[name+"/"+mode]=np.interp(timestamps,fit["hours"],line)
                    # A different information tier uses measured EGF/cell at each
                    # clock or 20h before it. No BrdU value sets this concentration.
                    for lag in (0,20):
                        effect=dose*np.exp(np.interp(timestamps-lag,[0,24,48,72],np.log(egf[dose])))
                        at=[]
                        for d,h in zip(effect,timestamps):
                            values=[np.interp(h,fit["hours"],fit["predictions"][f"{name}/{dd}/dose_daughters"]["pulse_"+pulse]) for dd in doses]
                            at.append(np.interp(np.log(max(d,.00001)),np.log(doses),values))
                        out[f"medium/{name}/lag_{lag}"]=np.asarray(at)
                for name,curve in list(out.items()):
                    if "/" not in name or name.startswith("24h/"):continue
                    out["24h_change/"+name]=np.clip(targets[0]+curve-curve[0],0,100)
                    if curve[0]>1.e-6:
                        out["24h_scale/"+name]=np.clip(targets[0]*curve/curve[0],0,100)
                output[arm]={k:v.tolist() for k,v in out.items()}
        common=set.intersection(*(set(row) for row in output.values()))
        scores={}
        for name in sorted(common):
            delta=np.array([np.asarray(output[f"{d}/{p}"][name])-v for d,a in y.items() for p,v in a.items()])
            scores[name]={"held_48_72_MAE":float(np.mean(abs(delta[:,1:]))),"48h_MAE":float(np.mean(abs(delta[:,1]))),
                          "72h_MAE":float(np.mean(abs(delta[:,2]))),"24h_abs_error":float(np.mean(abs(delta[:,0])))}
        score[pulse]=scores
        if pulse=="1":
            trajectories=output
    return {"forecast_sha256":LOCK,"figures":RAW,"observed_pct":y,"measured_relative_EGF":egf,
            "hours":timestamps.tolist(),"primary_pulse_hours_assumed":1,"scores_by_pulse_h":score,
            "primary_pulse_predictions":trajectories,"uncertainty":"Source reports SEM over 2–5 replicates; bar means recovered to approximately half a percentage point. Pulse duration unconfirmed."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","forecast","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    a.output.write_bytes(gzip.compress(json.dumps(evaluate(a.source,a.forecast),sort_keys=True,allow_nan=False).encode(),mtime=0))

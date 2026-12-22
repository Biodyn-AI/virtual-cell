"""Freeze and transfer native RB and empirical dose responses using Harvard 24 h only."""
import argparse
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import least_squares

from lineage_clock import load,save
from rb_growth_gate_model import IMAGING_SHA
from rb_growth_gate_native import ASSAY_DOSES
from rb_independent_division import digest

FROZEN_SHA="d930a606b13a3ed6accc3609902fd2c82d88f6481be29f08f1dce5400f60a4a8"
DENSE_SHA="866e028bc5fa02088ab74935afbc22e500b79208a0d3c5a41a7d9c83849e1cce"
CLOCKS=(24,48,72)
METHODS=("native_nominal","native_scale","native_floor","native_bypass","native_flexible",
         "native_mono","native_two_mono","native_vehicle_floor","hill","unit_hill","hill_vehicle_floor",
         "occupancy","interpolation","no_change")
KI_UM=.011


def apparent_dose(dose,bypass):
    """Translate an uninhibited reaction fraction into an equivalent ordinary dose."""
    return (1-bypass)*np.asarray(dose)/(1+bypass*np.asarray(dose)/KI_UM)


def signal_floor(fold,floor):
    return floor+(1-floor)*fold


def splits(doses,stage):
    ids=np.arange(len(doses))
    selections=[[i] for i in ids] if stage=="leave_one_dose" else [[1,2,4,5]]
    for held in selections:
        yield np.setdiff1d(ids,held),np.asarray(held)


def vehicle_summaries(wells):
    q=(.01,.05,.10,.25,.5,.75,.9)
    values=np.mean([np.quantile(v,q) for v in wells],axis=0)
    if not np.isfinite(values).all() or values[4]<=0:
        raise ValueError("Invalid control intensity distribution")
    return {str(k):float(v/values[4]) for k,v in zip(q,values)}


def harvard_control(path):
    from openpyxl import load_workbook
    if digest(path)!=IMAGING_SHA:
        raise ValueError("Harvard 24 h microscopy identity changed")
    wells=defaultdict(list)
    with ZipFile(path) as z:
        book=load_workbook(BytesIO(z.read("HMS_Dataset_20304_data_file.xlsx")),read_only=True,data_only=True)
        try:
            rows=iter(book["MCF10A_24h_Nuclear"].values)
            header=next(rows)
            name,well,signal=[header.index(v) for v in ("DrugName","well","Cy3_0002")]
            for r in rows:
                if r[name]=="DMSO":
                    wells[r[well]].append(float(r[signal]))
        finally:
            book.close()
    if len(wells)!=4:
        raise ValueError("Expected all four Harvard control wells")
    return vehicle_summaries(list(wells.values()))


def curves(native):
    output={}
    for hour,rows in native["panel"].items():
        doses=np.array(sorted(float(k) for k in rows if float(k)>0))
        parts={}
        for label,weight in (("hyper",0.),("one_mono",1/14),("two_mono",2/14)):
            def pool(r):
                return r["pRBpp"]+weight*(r["pRBp"]+r["pRBc2"])
            reference=pool(rows["0.0"])
            fold=np.array([pool(rows[str(k)])/reference for k in doses])
            if np.any(fold<=0):
                raise ValueError("Nonpositive native phospho-RB pool")
            parts[label]=np.log2(fold)
        output[int(hour)]=(np.log10(doses),parts)
    return output


def response(method,par,doses,grid,vehicle_floor,training):
    d=np.asarray(doses,float)
    if np.any(d<=0) or not np.isfinite(d).all():
        raise ValueError("Expected finite, positive assay doses in micromolar")
    if method=="interpolation":
        xp,yp=training
        return np.interp(np.log10(d),np.log10(xp),yp)
    if method=="no_change":
        return np.zeros_like(d)
    scale=10**par.get("log_scale",0.)
    slope=par.get("slope",1.)
    floor=vehicle_floor if method.endswith("vehicle_floor") else par.get("floor",0.)
    if method.startswith("native"):
        eff=KI_UM*(d*scale/KI_UM)**slope
        eff=apparent_dose(eff,par.get("bypass",0.))
        x,panels=grid
        pool={"native_mono":"one_mono","native_two_mono":"two_mono"}.get(method,"hyper")
        # Near saturation use the simulated endpoint rather than extrapolating
        # beyond the ODE grid. The fitted half-response stays inside the grid.
        fold=np.exp2(np.interp(np.log10(eff),x,panels[pool]))
    else:
        fold=1/(1+(d*scale/KI_UM)**slope)
    return np.log2(signal_floor(fold,floor))


def calibrate(doses,y,grid,vehicle_floor):
    bounds={"log_scale":(-3.,2.),"floor":(0.,.5),"slope":(.25,4.),"bypass":(0.,.5)}
    specs={
        "native_scale":("log_scale",),"native_floor":("log_scale","floor"),
        "native_bypass":("log_scale","bypass"),"native_flexible":("log_scale","floor","slope"),
        "native_mono":("log_scale","floor"),"native_two_mono":("log_scale","floor"),
        "native_vehicle_floor":("log_scale",),"occupancy":("log_scale",),"unit_hill":("log_scale","floor"),
        "hill":("log_scale","floor","slope"),"hill_vehicle_floor":("log_scale","slope")}
    fits={}
    for name in METHODS:
        keys=specs.get(name,())
        if not keys:
            fits[name]={}
            continue
        def residual(v):
            return response(name,dict(zip(keys,v)),doses,grid,vehicle_floor,(doses,y))-y
        initial={"log_scale":-1.4,"floor":.1,"slope":1.,"bypass":.1}
        opt=least_squares(residual,[initial[k] for k in keys],
            bounds=tuple(zip(*(bounds[k] for k in keys))),ftol=1e-9,xtol=1e-9,gtol=1e-9,max_nfev=3000)
        if not opt.success:
            raise ValueError(f"{name} did not converge on donor doses")
        fits[name]=dict(zip(keys,map(float,opt.x)))
    return fits


def freeze(parent,native,vehicle,prior):
    assays={r["dose"]:r for r in parent["records"] if r["drug"]=="Palbociclib"}
    doses=np.array(sorted(assays))
    if not np.array_equal(doses,ASSAY_DOSES[1:]):
        raise ValueError("Missing biochemical calibration concentrations")
    y=np.log2([assays[d]["measured_pRB_ratio"] for d in doses])
    grid=curves(native)
    observed_prior=prior["readings"]
    discrepancy=max(abs(2**response("native_nominal",{},[d],grid[24],0.,None)[0]-
        observed_prior[str(d)]["abundance"]/observed_prior["0.0"]["abundance"]) for d in doses)
    if discrepancy>1e-5:
        raise ValueError("Native 24 h trajectory differs from published precursor")
    def build(train,targets):
        q=vehicle["0.05"]
        fits=calibrate(doses[train],y[train],grid[24],q)
        forecasts={}
        for h in CLOCKS:
            estimates={k:response(k,v,targets,grid[h],q,(doses[train],y[train])) for k,v in fits.items()}
            forecasts[str(h)]={str(float(d)):{k:float(v[i]) for k,v in estimates.items()} for i,d in enumerate(targets)}
        return dict(training_doses=doses[train].tolist(),parameters=fits,forecasts=forecasts)
    output={"training":{str(d):float(v) for d,v in zip(doses,y)},"vehicle_quantiles":vehicle,
            "old_24h_max_fold_discrepancy":discrepancy}
    for stage in ("leave_one_dose","three_calibration_doses"):
        output[stage]=[build(train,doses[held]) for train,held in splits(doses,stage)]
    output["all_doses"]=build(np.arange(7),np.unique(np.r_[doses,3.]))
    return output


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("harvard","native","parent","prior","out"):
        cli.add_argument(key,type=Path)
    a=cli.parse_args()
    if digest(a.parent)!=FROZEN_SHA or digest(a.prior)!=DENSE_SHA:
        cli.error("Unrecognized Harvard calibration or native baseline")
    fits=freeze(load(a.parent),load(a.native),harvard_control(a.harvard),load(a.prior))
    save(a.out,dict(**fits,native_sha256=digest(a.native),harvard_sha256=IMAGING_SHA))

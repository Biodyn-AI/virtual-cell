"""Recover phase-resolved one-hour pRB/tRB histograms in Kim et al. (2025)."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import median_filter

from lineage_clock import load,save
from rb_independent_division import digest
from rb_response_score import FIT_SHA

ACUTE_SHA="8f3ac0bd37169e94e7b1ac627452e8e00fdf8bf27a3028c0b7021a012101748e"
FIGURES=("dbdb8b99ad3cbbb11060f5c37a7b9abe2838d743004580eea8dbdb5d5beb3331",
         "1ae40bdc8ed5ad7dbd52eae505c7071a93036f3618312c685cacbc83333feb56")
# Figure 4e overlays gray DMSO, green palbociclib, and red triple-CDK inhibition.
# A bit marks a layer in each semitransparent fill. Figure 5f overlays full (gray)
# and withdrawn (red) media in a separate panel per drug.
PALETTES=(
    [[255,255,255],[154,154,156],[104,191,146],[63,145,104],
     [242,122,128],[198,87,90],[178,98,81],[160,81,65]],
    [[255,255,255],[160,160,160],[242,128,128],[200,88,88]])


def median_bounds(x,height,clipped):
    if not np.isfinite(height).all() or min(height)<0 or sum(height)<=0:
        raise ValueError("Empty or invalid observed density")
    observed=float(np.interp(height.sum()/2,np.cumsum(height)-height/2,x))
    candidates=[observed,*[float(x[k]) for k in clipped]]
    return dict(visible=observed,low=min(candidates),high=max(candidates))


def histogram(image,box,panel,layer,cap,tolerance,include_low=False):
    x0,y0,x1,y1=box
    crop=image[y0+2:y1-1,x0+2:x1-1].astype(float)
    colors=np.array(PALETTES[panel])
    distance=np.sum((crop[:,:,None,:]-colors)**2,axis=3)
    ids=distance.argmin(axis=2)
    mask=((ids & layer)!=0)&(distance.min(axis=2)<=tolerance**2)
    if panel==1:
        # Percentages printed in the upper left of each panel are annotations.
        # Mask them explicitly while retaining the low-intensity histogram below.
        mask[:int(.53*len(mask)),:int(.39*mask.shape[1])]=False
    height=median_filter(mask.sum(axis=0).astype(float),size=5,mode="nearest")
    x=(np.arange(len(height))+2)/(x1-x0)*cap
    # A curve reaching the upper plot boundary might contain unprinted mass.
    # Require local agreement to reject isolated JPEG/glyph artifacts.
    clipped=np.flatnonzero(median_filter(mask[:4].sum(axis=0),size=5)>=2)
    stats=median_bounds(x,height,clipped)
    if include_low:
        # Choose the dim vehicle state without any drug measurements. Otsu
        # maximizes the between-group variance of the weighted plotted bins.
        mass=np.cumsum(height)
        total=mass[-1]
        moment=np.cumsum(x*height)
        valid=(mass>0)&(mass<total)
        between=np.full_like(height,-np.inf)
        between[valid]=(moment[-1]*mass[valid]-moment[valid]*total)**2/(mass[valid]*(total-mass[valid]))
        cut=int(np.argmax(between))+1
        low=median_bounds(x[:cut],height[:cut],[])["visible"]
        stats.update(otsu_cut=float(x[cut-1]),dim_median=low,dim_over_all=low/stats["visible"])
    # Conditional plotted mass only: the paper clips the highest bins vertically.
    return dict(**stats,visible_below_half_scale=float(height[x<cap/2].sum()/height.sum()),
                clipped_span=([float(x[clipped[0]]),float(x[clipped[-1]])] if len(clipped) else None))


def read_panels(raw,tolerance):
    images=[]
    for i,sha in enumerate(FIGURES):
        p=raw/f"fig-{i:03d}.jpg"
        if digest(p)!=sha:
            raise ValueError("Expected embedded figure from original PDF")
        with Image.open(p) as im:
            images.append(np.asarray(im.convert("RGB")))
    panels={}
    for phase,x0,x1 in (("G1",322,589),("S",657,925),("G2",998,1265)):
        box=(x0,1229,x1,1392)
        panels["Fig4e_full_"+phase]={arm:histogram(images[0],box,0,mask,3.,tolerance)
                                     for arm,mask in (("DMSO",1),("palbociclib",2))}
    for phase,y0,y1 in (("S",526,646),("G2",675,795)):
        for medium,mask in (("full",1),("withdraw8",2)):
            panels["Fig5f_"+medium+"_"+phase]={
                arm:histogram(images[1],(x0,y0,x1,y1),1,mask,.9,tolerance)
                for arm,x0,x1 in (("DMSO",1211,1408),("palbociclib",1463,1660))}
    return panels


def score(raw,acute,fit):
    if digest(acute)!=ACUTE_SHA or digest(fit)!=FIT_SHA:
        raise ValueError("Unexpected prospectively frozen model")
    profiles=load(acute)["protocols"]
    donor=load(fit)["all_doses"]["forecasts"]["24"]["1.0"]
    outputs={}
    for threshold in (25,40,60):
        estimates=read_panels(raw,threshold)
        for key,obs in estimates.items():
            a,b=obs["palbociclib"],obs["DMSO"]
            obs["observed_log2"]=float(np.log2(a["visible"]/b["visible"]))
            obs["observed_bounds"]=[float(np.log2(a["low"]/b["high"])),float(np.log2(a["high"]/b["low"]))]
            grid=profiles["withdraw8_1h" if "withdraw8" in key else "fed_1h"]
            methods={k:p["pRB_fraction_log2_over_vehicle"] for k,p in grid.items()}
            methods.update({k+"_abundance":p["log2_pRB_over_vehicle"][0] for k,p in grid.items()})
            methods.update({k:donor[k] for k in ("hill","unit_hill","occupancy","interpolation","no_change")})
            methods["hill_one_24th"]=donor["hill"]/24
            methods["nominal_occupancy"]=float(np.log2(.011/1.011))
            obs["predictions"]=methods
        for key,obs in estimates.items():
            if "withdraw8" in key:
                obs["predictions"]["matched_full_medium"]=estimates[key.replace("withdraw8","full")]["observed_log2"]
            lo,hi=obs["observed_bounds"]
            obs["abs_error"]={m:abs(v-obs["observed_log2"]) for m,v in obs["predictions"].items()}
            obs["min_error_in_bounds"]={m:max(lo-v,v-hi,0.) for m,v in obs["predictions"].items()}
        outputs[str(threshold)]=estimates
    return dict(forecast_sha256=ACUTE_SHA,figure_sha256=FIGURES,panels=outputs)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("raw","acute","fit","out"):
        cli.add_argument(key,type=Path)
    a=cli.parse_args()
    save(a.out,score(a.raw,a.acute,a.fit))

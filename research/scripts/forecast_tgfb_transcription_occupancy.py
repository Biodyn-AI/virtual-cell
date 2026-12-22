"""Fit bounded downstream SMAD response functions on Hartmann data before testing distinct cultures."""
import argparse
from pathlib import Path

import numpy as np

from forecast_bohn_smad_state import OUT
from forecast_tgfb_myc_repression import FIT
from forecast_tgfb_rna_delay import delayed_activity
from forecast_tgfb_smad_rna import CLOCKS, exponential_response, smad_signals
from score_flat90_transfer import RESULTS, ROOT, read_json, require, save, sha
from score_tgfb_smad_rna import SEALED, SEAL

FORECAST=RESULTS/"tgfb_occupancy_transfer_forecasts.json.gz"
PLAN=ROOT/"docs/TGFB_SATURATING_TRANSCRIPTION_PLAN.md"


def occupancy(activity, k):
    s=np.asarray(activity)
    require(np.isfinite(s).all() and s.min()>=0. and s.max()<=1. and (k is None or k>0),
            "Invalid normalized receptor signal or half-activation value")
    return s if k is None else s*(1+k)/(s+k)


def fit_gain(basis, observed, repression):
    gains=np.array(sorted(np.arange(-95,1 if repression else 301)/100.,key=abs))
    require(basis.shape==observed.shape and np.isfinite(observed).all(), "Unpaired donor measurements")
    errors=np.abs(np.log2(1+gains[:,None]*basis.ravel())-observed.ravel()).mean(axis=1)
    ix=errors.argmin()
    return gains[ix],errors[ix]


def forecast(omex):
    require(sha(SEALED)==SEAL and sha(FIT)=="ad89bd97f7aa991d6fa0764fcddf92428a8da2021c7e9251a4a3c45109e125d9","Changed donor")
    donor=read_json(SEALED)
    myc=read_json(FIT)
    half_step=donor["step_minutes"]
    activities={float(d):np.clip((np.array(v)-donor["ratios"]["0.0"])/donor["donor_max_excess"],0,1)
                for d,v in donor["ratios"].items()}
    extra=smad_signals(omex,half_step,(0.,100.,160.,200.))
    for ref in (0.,100.,200.):
        require(np.allclose(extra[ref],donor["ratios"][str(ref)],rtol=1e-8,atol=1e-10),"Dose replay disagrees")
    activities[160.]=np.clip((np.array(extra[160.])-extra[0.])/donor["donor_max_excess"],0,1)
    roster={**donor["genes"],"MYC":dict(half_minutes=myc["variants"]["native"]["direct"]["half_minutes"],
                                        id="ENSG00000136997",donor=myc["donor"])}
    fit_ix=(np.asarray(CLOCKS)/half_step).astype(int)
    thresholds=[None,3.,1.,.3,.1,.03]
    rows={}
    for k in thresholds:
        inputs=[occupancy(activities[d],k) for d in (2.5,100.)]
        fits={}
        for gene,v in roster.items():
            if not v["donor"] or not v["donor"]["eligible"]:
                fits[gene]=dict(gain=0.,loss=None)
                continue
            basis=np.array([exponential_response(x,v["half_minutes"],half_step)[fit_ix] for x in inputs])
            gain,loss=fit_gain(basis,np.array(v["donor"]["log2"]),gene=="MYC")
            fits[gene]=dict(gain=gain,loss=loss)
        rows[str(k)]=dict(k=k, fits=fits, panel_mean_loss=np.mean([x["loss"] for g,x in fits.items() if g!="MYC" and x["loss"] is not None]),
                           MYC_loss=fits["MYC"]["loss"])
    require(all(rows["None"]["fits"][g]["gain"]==v["gain"] for g,v in donor["genes"].items()),
            "Linear control failed to recover all original RNA gains")
    chosen=min(rows.values(),key=lambda x:x["panel_mean_loss"])
    myc_chosen=min(rows.values(),key=lambda x:x["MYC_loss"])
    states=read_json(OUT)
    require(sha(OUT)=="dedd8dc32ce3cd58717d4271ee4b54e680cb727d488a239d874c7aa234343003","Changed quiescent imaging")
    time=np.arange(len(activities[100.]))*half_step
    quiescent=np.clip(np.interp(time,states["minutes"],np.mean(states["repeat_excess"]["Quiescent"],axis=0))/
                      states["proliferating_normalizer"],0,1)
    scenarios={"GSE122093":(activities[160.],[720]),"GSE89152":(activities[200.],[1440]),
               "known_quiescent":(quiescent,[180,360])}
    predictions={}
    for study,(activity,clocks) in scenarios.items():
        predictions[study]={}
        for label,row,delay in (("linear_direct",rows["None"],0.),("linear_delayed",rows["None"],480.),
                                ("shared_occupancy",chosen,0.),("MYC_occupancy",myc_chosen,0.)):
            effective=delayed_activity(occupancy(activity,row["k"]),delay,half_step)
            selected={"MYC":roster["MYC"]} if label=="MYC_occupancy" else roster
            ix=(np.asarray(clocks)/half_step).astype(int)
            predictions[study][label]={g:np.log2(1+row["fits"][g]["gain"]*exponential_response(effective,v["half_minutes"],half_step)[ix]).tolist()
                                       for g,v in selected.items()}
    return dict(fit_grid=rows,chosen_panel_k=chosen["k"],chosen_MYC_k=myc_chosen["k"],predictions=predictions,
                source_ids={g:v["id"] for g,v in roster.items()},historical=donor["historical"],plan_sha256=sha(PLAN),
                runner_sha256=sha(Path(__file__)),original_donor_sha256=SEAL,MYC_donor_sha256=sha(FIT),omex_sha256=sha(omex))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("omex",type=Path)
    save(FORECAST,forecast(parser.parse_args().omex))
    print(sha(FORECAST))

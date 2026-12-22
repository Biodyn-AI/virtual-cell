"""Project cumulative fate forecasts onto the set of valid four-horizon probabilities."""
import argparse
from pathlib import Path

import numpy as np

from daughter_competing_hazards import NEW_CLOCKS, predict
from daughter_fates import HORIZONS, evaluate, joint, prepare
from daughter_reporter_history import eligible
from lineage_clock import load, save
from rb_independent_division import digest

FIRST_CLOCKS=(1,7,13)
MODES=("velocity","paired_velocity","lagged_phase_velocity")


def increasing(series):
    """Least-squares isotonic projection, using interval means for four horizons."""
    prefix=np.cumsum(np.column_stack([np.zeros(len(series)),series]),axis=1)
    fitted=np.empty_like(series)
    for j in range(series.shape[1]):
        # For each possible left endpoint, find the minimum mean of any
        # containing interval. The largest such lower bound is the fitted value.
        ends=np.arange(j+1,series.shape[1]+1)
        lower=[np.min((prefix[:,ends]-prefix[:,[start]])/(ends-start),axis=1) for start in range(j+1)]
        fitted[:,j]=np.max(lower,axis=0)
    return fitted


def simplex(values):
    sorted_values=np.sort(values,axis=2)[:,:,::-1]
    offsets=(np.cumsum(sorted_values,axis=2)-1)/np.arange(1,values.shape[2]+1)
    threshold=offsets.max(axis=2,keepdims=True)
    return np.maximum(values-threshold,0.)


def ordered(probabilities):
    """Dykstra projection onto row simplices and monotone event incidences."""
    current=np.array(probabilities,dtype=float,copy=True)
    simplex_residual=np.zeros_like(current)
    order_residual=np.zeros_like(current)
    for _ in range(300):
        before=current
        step=before+simplex_residual
        unit=simplex(step)
        simplex_residual=step-unit
        step=unit+order_residual
        current=step.copy()
        for event in (1,2):
            current[:,:,event]=increasing(step[:,:,event])
        order_residual=step-current
        if np.max(abs(current-before))<1e-12 and np.max(abs(current-unit))<1e-12:
            return current
    raise ArithmeticError("Projection failed to converge")


def benchmark(workbook,donors,models):
    groups=prepare(workbook,FIRST_CLOCKS+NEW_CLOCKS)
    scores={}
    for arm,group in groups.items():
        rows=eligible(group,True)
        hours=np.array([r["hour"] for r in rows])
        observed=np.eye(4)[np.array([r["fates"] for r in rows])]
        donor=[r for name,rs in donors.items() if name!=arm for r in rs]
        scores[arm]={}
        for mode in MODES:
            direct,hazard=predict(rows,mode,models[arm][mode])
            empirical=joint(donor,rows,mode)
            projected=ordered(direct)
            change=np.square(projected-observed).sum(axis=(1,2))-np.square(direct-observed).sum(axis=(1,2))
            if change.max()>1e-8:
                raise AssertionError("Projection increased a daughter's aggregate Brier loss")
            methods=dict(direct=direct,hazard=hazard,neighbors=empirical,projected=projected,
                         equally_weighted=.5*(projected+empirical))
            scores[arm][mode]={}
            for name,clocks in (("primary",FIRST_CLOCKS),("secondary",NEW_CLOCKS)):
                keep=np.isin(hours,clocks)
                selected=[r for r,k in zip(rows,keep) if k]
                scores[arm][mode][name]=dict(n=len(selected),maximum_loss_change=float(change[keep].max()),methods={})
                for method,p in methods.items():
                    q=p[keep]
                    values=evaluate(selected,q,clocks)
                    scores[arm][mode][name]["methods"][method]=dict(horizons=values,
                        joint_mean=float(np.mean([values[str(h)]["mean"]["multiclass_brier"] for h in HORIZONS])),
                        nonmonotone_events=int(np.any(np.diff(q[:,:,1:3],axis=1)<-1e-10,axis=(1,2)).sum()))
    return scores


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("workbook","donors","fits","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--sha256",required=True)
    args=cli.parse_args()
    fitted=load(args.fits)
    if digest(args.fits)!=args.sha256 or digest(args.donors)!=fitted["donor_sha256"]:
        cli.error("Unrecognized fit or donor combination")
    save(args.output,dict(fits_sha256=args.sha256,arms=benchmark(args.workbook,load(args.donors)["donors"],fitted["fits"])))

"""Predict nuclear count 24 h ahead from four live counts spaced eight hours apart."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from count_external_onset import forecast, library, local
from lineage_clock import load


def predict(counts, fit, raw=None, peer=None, neighbor=None):
    y=np.asarray(counts,float)
    if y.shape!=(4,) or not np.isfinite(y).all() or np.min(y)<0 or y[-1]<=0:
        raise ValueError("Supply four finite nonnegative counts and a positive latest count")
    if (peer is None)!=(neighbor is None):
        raise ValueError("Provide both empirical log2 changes or neither")
    if peer is not None and not np.isfinite([peer,neighbor]).all():
        raise ValueError("Empirical changes must be finite")
    x=np.log2(y+1)
    methods=local(x) if raw is None else forecast(x,48,[],library(raw))[0]
    if peer is not None:
        weights=fit["weights"]
        if weights[3]!=0:
            raise ValueError("This calibration requires the historical peer's early rate")
        methods["source_blend"]=float(np.dot(weights[:3],[peer,neighbor,methods["trend16"]]))
        methods["same_dose_peer"]=float(peer)
        methods["neighbor_dose"]=float(neighbor)
    out={}
    for method,value in methods.items():
        projected=max(0.,(y[-1]+1)*2**value-1)
        row={"forecast_count":float(projected),"log2_change_with_offset":float(value)}
        if method in fit["sigmoids"]:
            a,b=fit["sigmoids"][method]
            row["gutu_calibrated_sharp_risk"]=float(expit(a-b*value))
        out[method]=row
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("counts",nargs=4,type=float)
    cli.add_argument("--stanford-raw",type=Path)
    cli.add_argument("--peer-log2-change",type=float)
    cli.add_argument("--neighbor-log2-change",type=float)
    args=cli.parse_args()
    fit=load(Path(__file__).resolve().parents[1]/"results/count_external_onset_breast_frozen.json.gz")["fit"]
    try:output=predict(args.counts,fit,args.stanford_raw,args.peer_log2_change,args.neighbor_log2_change)
    except ValueError as exc:cli.error(str(exc))
    print(json.dumps(output,indent=2,sort_keys=True))

"""Report event/censor and binary errors with all rivals reselected across whole acquisitions."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_hspc_sister_clock import losses
from repeat_hspc_sister_models import horizon_labels
from repeat_hspc_sister_seal import validate
from repeat_hspc_sister_source import sha
from repeat_morphology_mass_score import paired_gain


def distinct_field(survival, nominee):
    # Identify numerical aliases across all enrolled families and all four clocks.
    mask = np.max(np.abs(survival - survival[nominee]), axis=(1, 2)) >= 1e-12
    mask[nominee] = True
    return mask


def brier_bounds(prob, true, known, nominee):
    loss=(prob-true[:,None])**2
    measured=loss-loss[:,[nominee]]
    at0=prob**2-prob[:,[nominee]]**2
    at1=(1-prob)**2-(1-prob[:,[nominee]])**2
    return (np.where(known[:,None],measured,np.minimum(at0,at1)),
            np.where(known[:,None],measured,np.maximum(at0,at1)))


def analyze(panel, matrix, keep, names, nominee):
    ix=np.flatnonzero(keep)
    if not len(ix):return {"measured":0}
    groups=panel.group.to_numpy()[ix]
    dates=sorted(set(groups))
    date_means=np.array([matrix[ix[groups==d]].mean(0) for d in dates])
    scores=date_means.mean(0)
    out={"measured":len(ix),"dates":dates,"ranking":sorted(dict(zip(names,scores.tolist())).items(),key=lambda z:z[1]),
         "date_errors":{d:dict(zip(names,v.tolist())) for d,v in zip(dates,date_means)}}
    if len(dates)>=2:
        out.update(paired_gain(date_means,nominee,names,42))
    return out


def score(folder, auth):
    receipt=validate(folder,auth)
    source=folder/"source"
    gate=json.loads((source/"held_receipt.json").read_text())
    if gate["files"]!={"held.csv":sha(source/"held.csv"),"joint_seal_sha256":auth}:
        raise ValueError("Unauthenticated later division clocks")
    frame=pd.read_csv(source/"early.csv", dtype={"group":str}).merge(
        pd.read_csv(source/"held.csv"),on="id",validate="1:1")
    with np.load(folder/receipt["bank"]) as z:
        names=z["names"].tolist(); s=z["survival"]
        if z["ids"].tolist()!=frame.id.tolist():raise ValueError("Physical risk sets differ")
    nominee=names.index(receipt["nominee"]);out={}
    distinct=distinct_field(s,nominee)
    distinct_names=np.asarray(names)[distinct].tolist()
    for site,ix in frame.groupby("site",sort=True).indices.items():
        p=frame.iloc[ix].reset_index(drop=True);v=s[:,ix]
        t=p.wait.to_numpy(); y=p.event.to_numpy(dtype=bool)
        known,binary=horizon_labels(t,y,6)
        prob=1-v[:,:,2].T
        panels={}
        for h in (6,12):
            m=np.column_stack([losses(vv,t,y,through=h) for vv in v])
            informative=(t>=2)|y
            active_groups=set(p.group[informative])
            includes=p.group.isin(active_groups).to_numpy()
            panels[f"censored_log_{h}h"]=analyze(p,m,includes,names,nominee)
            if h==6:
                panels["distinct_forecast_sensitivity"]=analyze(
                    p, m[:,distinct], includes, distinct_names, distinct_names.index(names[nominee])
                )
                alternate=np.column_stack([losses(vv,p.alt_wait.to_numpy(),p.alt_event.to_numpy(),through=h) for vv in v])
                panels["cutoff_as_event"]=analyze(p,alternate,includes,names,nominee)
                if site=="Paris adult":
                    from repeat_hspc_sister_source import CUTOFFS
                    far=p.group.map(CUTOFFS).to_numpy()-p.decision_hour.to_numpy()>2
                    panels["away_from_admin_cutoff"]=analyze(p,m,includes&far,names,nominee)
        panels["observed_6h_Brier"]=analyze(p,(prob-binary[:,None])**2,known,names,nominee)
        lo,hi=brier_bounds(prob,binary.astype(float),known,nominee)
        rivals=np.arange(len(names))!=nominee
        limits=[np.stack([b[p.group==d].mean(0) for d in p.group.unique()]).mean(0) for b in (lo,hi)]
        panels["six_hour_unresolved_paired_Brier_gain_bounds"]=[float(b[rivals].min()) for b in limits]
        panels["coverage"]={"issued":len(p),"witnessed_through_end":int(y.sum()),"event_by_6h":int(binary.sum()),
                            "known_6h":int(known.sum()),"unknown_6h":int((~known).sum()),
                            "unresolved_before_2h":int((~y&(t<2)).sum()),
                            "physical_group_sizes":p.groupby("group").size().to_dict()}
        out[site]=panels
    dest=folder/"scores.json"
    dest.write_text(json.dumps({"seal_sha256":auth,"target_sha256":sha(source/"held.csv"),
                                "nominee":receipt["nominee"],"sites":out},indent=2,sort_keys=True,allow_nan=False)+"\n")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("authorized")
    args=p.parse_args()
    reports=score(args.folder,args.authorized)
    print({k:(a["censored_log_6h"].get("rank"),a["censored_log_6h"].get("gain")) for k,a in reports.items()},flush=True)

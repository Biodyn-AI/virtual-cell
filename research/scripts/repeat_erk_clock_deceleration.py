"""Issue and score the pre-registered deceleration correction on both native-clock sites."""
import argparse
import json
from pathlib import Path

import numpy as np
from repeat_erk_native_clock_score import compare_blocks
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz

CORRECTED="corrected/deceleration"


def derived(x, names, original):
    first,second=np.diff(x[:,1:4],axis=1).T
    same=first*second>0
    decelerating=same&(np.abs(second)<np.abs(first))
    def col(name):
        return original[:,names.index("standardized/"+name)]
    adapted,stable=col("calibrated_field_adaptation"),col("calibrated_no_temporal_adaptation")
    return {CORRECTED:np.where(decelerating,adapted,stable),
            "control/deceleration_without_offset":np.where(decelerating,col("field_adaptation"),col("no_temporal_adaptation")),
            "control/equal_mixture":.5*(adapted+stable),
            "control/consistent_direction":np.where(same,adapted,stable),
            "control/reversed_deceleration":np.where(decelerating,stable,adapted)},decelerating


def issue(folder):
    registered=json.loads((folder/"masked.json").read_text())
    source=json.loads((folder/"predictions.json").read_text())
    if (digest(folder/"masked.npz")!=registered["packet"] or digest(folder/"predictions.npz")!=source["sha256"]
        or source["packet_sha256"]!=registered["packet"] or source["methods"]!=39
        or (folder/"held_observations.npz").exists()):
        raise ValueError("Both original outcome-blind complete forecast banks are required")
    with np.load(folder/"masked.npz") as packet,np.load(folder/"predictions.npz") as original:
        names=original["names"].tolist()
        ids=packet["ids"]
        if not np.array_equal(ids,original["labels"]):
            raise ValueError("Original query IDs differ")
        addition,accept=derived(packet["query_x"],names,original["values"])
        roster=[*names,*addition]
        values=np.column_stack([original["values"],*addition.values()])
    if len(set(roster))!=44 or not np.isfinite(values).all():
        raise ValueError("Missing or repeated external field")
    file=folder/"deceleration_predictions.npz"
    save_npz(file,dict(ids=ids,names=np.array(roster),values=values,used_geometric=accept))
    save_json(folder/"deceleration_predictions.json",dict(source=source["sha256"],packet=registered["packet"],
              forecasts=digest(file),registered_plan=digest(folder/"registered_deceleration.md"),rows=len(ids),methods=44))


def score(folder, restored):
    record=json.loads((folder/"deceleration_predictions.json").read_text())
    orig=json.loads((folder/"held_scores.json").read_text())
    if (digest(restored/"clocked/deceleration_predictions.npz")!=record["forecasts"]
        or digest(folder/"deceleration_predictions.npz")!=record["forecasts"]
        or record["source"]!=orig["issue_sha256"] or digest(folder/"held_observations.npz")!=orig["observations_sha256"]
        or digest(folder/"registered_deceleration.md")!=record["registered_plan"]
        or digest(folder/"masked.npz")!=record["packet"]):
        raise ValueError("Restored additional bank or verified original paired endpoints required")
    with (np.load(folder/"deceleration_predictions.npz") as bank,np.load(folder/"held_observations.npz") as out,
          np.load(folder/"tracking.npz") as track,np.load(folder/"masked.npz") as packet):
        if not all(np.array_equal(bank["ids"],file["ids"]) for file in (out,track,packet)):
            raise ValueError("Additional bank and endpoints have different rows")
        fields=track["fields"]
        names=bank["names"].tolist()
        predictions=bank["values"]
        truth=out["observed_log2_erk_ratio"]
        accept=bank["used_geometric"]
    report={"nominee":CORRECTED,"forecast_sha256":record["forecasts"],"studies":{},"fields":{}}
    errors={}
    for f,entry in orig["fields"].items():
        rows=fields==f
        observes=rows&np.isfinite(truth)
        if int(observes.sum())!=entry["observed"] or len(set(accept[rows]))!=1:
            raise ValueError("Physical coverage or within-field switch changed")
        errors[f]=np.abs(predictions[observes]-truth[observes,None]).mean(0)
        if not np.allclose(errors[f][:39],[entry["native_mae"][n] for n in names[:39]],rtol=0,atol=1e-12):
            raise ValueError("Recomputed original losses differ")
        report["fields"][f]={"applied_temporal_adaptation":bool(accept[rows][0]),"observed":int(observes.sum()),
                             "enrolled":int(rows.sum()),"native_mae":dict(zip(names,errors[f].tolist(),strict=True))}
    for site,specific in (("Bern","DMSO+DMSO"),("Baltimore","EGF10ng")):
        report["studies"][site]={}
        for units in ("native","field_iqr"):
            use=[f for f in errors if f.startswith(site+"/") and (units=="native" or orig["fields"][f]["issue_iqr"]>0)]
            labs=[orig["fields"][f]["condition"] for f in use]
            loss=np.array([errors[f]/(orig["fields"][f]["issue_iqr"] if units=="field_iqr" else 1.) for f in use])
            selected=np.array(labs)==specific
            report["studies"][site][units]={
                "fields":compare_blocks(loss,use,names,CORRECTED),
                "conditions":compare_blocks(loss,labs,names,CORRECTED),
                "specified_stratum":{"condition":specific,"fields":int(selected.sum()),
                 "method_mae":dict(zip(names,loss[selected].mean(0).tolist(),strict=True))}}
    save_json(folder/"deceleration_scores.json",report)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--restored",type=Path)
    args=cli.parse_args()
    if args.restored is None:
        issue(args.folder)
    else:
        score(args.folder,args.restored)

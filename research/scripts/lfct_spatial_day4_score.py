"""Evaluate sealed fourth-day count predictions and event hazards on held LFCT wells."""
import argparse
import gzip
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from lfct_fields import xml_view
from lfct_spatial_continuous import FAMILIES, START, fitted_probs, geometry
from lfct_spatial_model import HORIZONS, digest, read_fields, records
from lfct_spatial_score import auc, score_events
from lineage_clock import load, save


def extended(raw, key, prefix):
    src = raw/f"MCF10A__20__Annotation__{key}.xml.gz"
    declared = set()
    with gzip.open(src) as stream:
        for _,node in ElementTree.iterparse(stream,events=("end",)):
            if node.tag=="SpotsInFrame":
                declared.add(int(node.attrib["frame"]))
            node.clear()
    end = next((i-1 for i in range(START+1,385) if i not in declared),384)
    view = xml_view(src,15.,end/4)
    for spot in view["spots"]:
        spot[2] *= prefix["width"]/view["width"]
        spot[3] *= prefix["height"]/view["height"]
    view.update(width=prefix["width"],height=prefix["height"])
    return view


def event_metrics(sample, geom, model):
    metrics = score_events(sample, model["coarse"], START)
    for key in list(metrics):
        if key!="by_zone":
            metrics[key] = {("coarse_"+m if m!="edge_distance" else m):v for m,v in metrics[key].items()}
    keep = sample["events"][:,0] >= START
    _, _, born, age, kind = sample["events"][keep].T
    terminal = kind!=0
    ending = kind[terminal]==2
    for method in FAMILIES:
        div,end = fitted_probs(model["fine"],method,sample["distance"][keep],geom["motion"][keep],born,age)
        marginal = np.array([1-div-end,div,end]).T
        p = (end/(div+end))[terminal]
        metrics["all_logloss"][method] = float(-np.mean(np.log(np.maximum(1.e-15,marginal[np.arange(len(kind)),kind]))))
        metrics["terminal_auc"][method] = auc(ending,p)
        metrics["terminal_logloss"][method] = float(-np.mean(np.log(np.maximum(1.e-15,np.where(ending,p,1-p))))) if len(p) else None
        metrics["ending_auc"][method] = auc(kind==2,end)
        metrics["division_auc"][method] = auc(kind==1,div)
    return metrics


def score(raw, results, frozen, expected):
    if digest(frozen)!=expected:
        raise ValueError("Fourth-day forecast checksum mismatch")
    locked = load(frozen)
    if (locked["model_sha256"]!=digest(Path(__file__).with_name("lfct_spatial_continuous.py")) or
            locked["ancestor_sha256"]!=digest(Path(__file__).with_name("lfct_spatial_model.py"))):
        raise ValueError("Forecast implementation changed")
    prefixes = read_fields(raw,results,START)
    views = {k:extended(raw,k,v) for k,v in prefixes.items()}
    fields = {}
    for name, view in views.items():
        model = locked["fields"][name]
        if model["anchor"]!=view["counts"][START]:
            raise ValueError("Receiving anchor changed")
        end = len(view["counts"])-1
        horizons = [(i,START+h) for i,h in enumerate(HORIZONS) if START+h<=end]
        actual = np.array([view["counts"][t] for _,t in horizons])
        counts = {k:[v[i] for i,_ in horizons] for k,v in model["counts"].items()}
        folds = []
        for _, t in horizons:
            eligible = [n for n in model["donors"] if len(views[n]["counts"])>t]
            if not eligible:
                raise ValueError("No reference wells have annotated this target")
            ratio = [max(.5,views[n]["counts"][t])/views[n]["counts"][START] for n in eligible]
            folds.append(model["anchor"]*np.exp(np.median(np.log(ratio))))
        counts["donor_fourth_day"] = folds
        absolute = {m:abs(pred-actual).tolist() for m,pred in counts.items()}
        log_errors = {m:abs(np.log2(np.maximum(.5,pred)/np.maximum(.5,actual))).tolist() for m,pred in counts.items()}
        fields[name] = {"last_annotated_frame":end,"target_frames":[t for _,t in horizons],"observed":actual.tolist(),
                        "counts":counts,"absolute_errors":absolute,"log2_errors":log_errors,
                        "events":event_metrics(records(view),geometry(view),model) if end>START else None}
    summary = {}
    for m in next(iter(fields.values()))["counts"]:
        recorded = [r for r in fields.values() if r["target_frames"]]
        complete = [r for r in recorded if r["target_frames"][-1]==384]
        summary[m] = {"macro_log2":float(np.mean([np.mean(r["log2_errors"][m]) for r in recorded])) if recorded else None,
                      "macro_nuclei":float(np.mean([np.mean(r["absolute_errors"][m]) for r in recorded])) if recorded else None,
                      "endpoint_log2":float(np.mean([r["log2_errors"][m][-1] for r in complete])) if complete else None,
                      "endpoint_nuclei":float(np.mean([r["absolute_errors"][m][-1] for r in complete])) if complete else None,
                      "wells":len(recorded),"endpoint_wells":len(complete)}
    events = [r["events"] for r in fields.values() if r["events"] is not None]
    metrics = {}
    for metric in ("all_logloss","terminal_logloss","terminal_auc","ending_auc","division_auc"):
        metrics[metric] = {}
        for m in events[0][metric] if events else []:
            values = [r[metric][m] for r in events if r[metric][m] is not None]
            metrics[metric][m] = {"wells":len(values),"mean":float(np.mean(values)) if values else None}
    return {"prediction_sha256":expected,"fields":fields,"count_performance":summary,"event_performance":metrics}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","results","frozen","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--sha256",required=True)
    args=p.parse_args()
    save(args.output,score(args.raw,args.results,args.frozen,args.sha256))
    print(digest(args.output))

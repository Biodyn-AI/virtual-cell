"""Predict six-hour mitosis risk using an observed sister, cell age and early bulk RB."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import expit

from lineage_clock import load, save
from rb_lineage_division import assess, coefficients, matrix, track_history, views
from score_gross_rppa_erk import MATRIX_SHA256

MODELS = ("age_time_ligand", "measured_RB", "sister", "family", "family_RB")
FAMILY_KEYS = ("mother_known","mother_lifetime_scaled","sister_divided","sister_recency")


def family_features(key, hour, history):
    _, parents, born, divided, children = history
    mother = (*key[:-1], parents[key])
    sister, = [d for d in children[mother] if d != key]
    elapsed = hour-divided.get(sister, np.inf)
    life = (born[key]-born[mother]-20)/12 if mother in born else 0.
    return [int(mother in born), life, int(elapsed>=0), float(np.exp(-elapsed/6)) if elapsed>=0 else 0.]


def measured_lag(hour, arm, signal):
    clocks = np.array(signal["hours"])
    available = clocks<=hour
    points = np.interp(hour - np.arange(10.,15.5,.5), clocks[available], np.array(signal[arm])[available])
    return float((points[0]/2 + points[-1]/2 + points[1:-1].sum())/10)


def measured_signals(path):
    if sha256(path.read_bytes()).hexdigest()!=MATRIX_SHA256:
        raise ValueError("Changed Gross RPPA data")
    with path.open() as handle:
        matrix_rows = {r["antibody"]:r for r in csv.DictReader(handle) if r["antibody"] in ("Rb","Rb_pS807_S811")}
    site, total = matrix_rows["Rb_pS807_S811"],matrix_rows["Rb"]
    clocks = [1,4,8,24]
    signals = {"hours":[0,*clocks]}
    for arm in ("PBS","EGF","HGF","OSM"):
        values = []
        for hour in clocks:
            key, ref = f"{arm}_{hour}", f"PBS_{hour}"
            values.append((float(site[key])-float(site[ref]))-(float(total[key])-float(total[ref])))
        signals[arm] = [0.,*values]
    return signals


def features_for_file(path, signal, cutoff=48):
    history = track_history(path,cutoff)
    rows = views(path,cutoff,history)
    for row in rows:
        _,well,field,line,tid = row["id"].split("/")
        row.update(zip(FAMILY_KEYS,family_features((well,field,line,int(tid)),row["hour"],history)))
        row["RB"] = measured_lag(row["hour"],row["arm"],signal)
    return rows


def design(rows, model):
    base = matrix(rows,"age_time_ligand",None)
    keys = []
    if model=="sister":
        keys = FAMILY_KEYS[2:]
    elif model.startswith("family"):
        keys = FAMILY_KEYS
    if "RB" in model:
        keys = [*keys,"RB"]
    return np.column_stack([base, *([r[k] for r in rows] for k in keys)])


def equal_field_weights(rows):
    names = np.array([r["field"] for r in rows])
    count = {f:int(np.sum(names==f)) for f in set(names)}
    return np.array([len(names)/(len(count)*count[f]) for f in names])


def freeze(folder, matrix_path):
    signal = measured_signals(matrix_path)
    donor_paths = sorted(p for arm in ("PBS","EGF","HGF") for p in folder.glob(arm+"_*.csv"))
    if len(donor_paths)!=10:
        raise ValueError("Expected ten PBS, HGF and EGF field files")
    donors = [r for p in donor_paths for r in features_for_file(p,signal)]
    weights = equal_field_weights(donors)
    y = np.array([r["split"] for r in donors],dtype=float)
    return {"signal":signal,"training_files":{p.name:sha256(p.read_bytes()).hexdigest() for p in donor_paths},
            "coefficients":{m:coefficients(design(donors,m),y,weights,"RB" in m) for m in MODELS},
            "donors":[r for r in donors if r["arm"]!="PBS"],"matrix_sha256":MATRIX_SHA256}


def predict(rows, locked):
    predictions = {k:expit(design(rows,k) @ w) for k,w in locked["coefficients"].items()}
    donor = locked["donors"]
    weights = equal_field_weights(donor)
    donor_labels = np.array([d["split"] for d in donor])
    prevalence = np.average(donor_labels,weights=weights)
    for name,keys,scales in [
            ("matched_age_time",("age","hour"),(3,6)),
            ("matched_age_time_sister",("age","hour","sister_divided"),(3,6,.35)),
            ("matched_family_RB",("age","hour",*FAMILY_KEYS,"RB"),(3,6,.7,.7,.35,.5,1))]:
        donor_x = np.array([[d[k] for k in keys] for d in donor])
        values = []
        for row in rows:
            delta = (donor_x - [row[k] for k in keys]) / scales
            kernel = np.exp(-.5*(delta**2).sum(axis=1)) * weights
            values.append((kernel @ donor_labels + 2*prevalence)/(kernel.sum()+2))
        predictions[name] = np.array(values)
    return predictions


def score(folder, frozen, expected):
    if sha256(frozen.read_bytes()).hexdigest()!=expected:
        raise ValueError("Training lock mismatch")
    locked = load(frozen)
    targets = sorted(folder.glob("OSM_*.csv"))
    if len(targets)!=6:
        raise ValueError("Expected the six OSM recordings")
    rows = [r for p in targets for r in features_for_file(p,locked["signal"])]
    predicted = predict(rows,locked)
    feature_keys = ("age","hour",*FAMILY_KEYS,"RB")
    checked = 0
    for path in targets:
        field = [r for r in rows if r["field"]==path.stem]
        for cutoff in (18,24,36,42):
            def past(records):
                return {(r["id"],r["hour"]):[r[k] for k in feature_keys] for r in records if r["hour"]<=cutoff}
            prefix = past(features_for_file(path,locked["signal"],cutoff))
            if prefix != past(field):
                raise ValueError("Past features changed with future frames")
            checked += len(prefix)
    return {"frozen_sha256":expected,"sources":{p.name:sha256(p.read_bytes()).hexdigest() for p in targets},
            "prefix_feature_checks":checked,"metrics":assess(rows,predicted),"rows":rows,
            "predictions":{k:v.tolist() for k,v in predicted.items()}}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","score"))
    for name in ("lineages","input","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--sha256")
    args=p.parse_args()
    payload=freeze(args.lineages,args.input) if args.mode=="freeze" else score(args.lineages,args.input,args.sha256)
    save(args.output,payload)

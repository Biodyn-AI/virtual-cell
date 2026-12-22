"""Forecast a confirmed MCF10A division using cell age and native signaling after growth-factor addition."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from kinase_division import auc
from lfct_growth_model import araujo_cycles, stage_hazard
from lineage_clock import load, save

AGES = (6, 12, 18, 24, 30)
SIGNALS = {"RB_delayed": ("refreshed", "RB", True), "RB_immediate": ("refreshed", "RB", False),
           "RB_single_dose": ("single", "RB", True), "ERK_delayed": ("refreshed", "ERK", True)}


def track_history(path, cutoff):
    tracks = defaultdict(set)
    parents = {}
    with path.open() as handle:
        for row in csv.DictReader(handle):
            hour = float(row["tmin"]) / 60
            if hour > cutoff:
                continue
            key = (row["well"], row["field"], row["lineage"], int(row["TID"]))
            mother = int(row["motherID"])
            if key in parents and parents[key] != mother:
                raise ValueError("Track with inconsistent parental identity")
            tracks[key].add(hour)
            parents[key] = mother
    children = defaultdict(list)
    for key, parent in parents.items():
        if parent:
            children[(*key[:-1], parent)].append(key)
    # Confirm a binary division only when the parent and both daughters are
    # connected on successive frames. This criterion already holds at birth.
    born, divided = {}, {}
    for parent, daughters in children.items():
        if parent not in tracks or len(daughters) != 2:
            continue
        when = max(tracks[parent]) + .5
        if all(min(tracks[d]) == when for d in daughters):
            born.update((d, when) for d in daughters)
            divided[parent] = when
    return tracks, parents, born, divided, children


def views(path, cutoff=48, history=None):
    tracks, _, born, divided, _ = history if history is not None else track_history(path, cutoff)
    rows = []
    for key in sorted(born):
        observed = tracks[key]
        split = divided.get(key, np.inf)
        for age in AGES:
            now = born[key] + age
            if now not in observed or now + 6 > 48:
                continue
            rows.append({"field": path.stem, "arm": path.stem.split("_")[0],
                         "id": "/".join(map(str, (path.stem, *key))), "age": age, "hour": now,
                         "split": now < split <= now + 6, "resolved": split <= now+6 or now+6 in observed})
    return rows


def signal_at(hours, curve, clocks, delayed):
    clocks = np.asarray(clocks, dtype=float)
    if not delayed:
        return np.interp(clocks, hours, curve)
    offsets = np.arange(10., 15.5, .5)
    samples = np.interp(clocks[:, None]-offsets, hours, curve)
    return (samples[:, 0]/2 + samples[:, -1]/2 + samples[:, 1:-1].sum(axis=1)) / (len(offsets)-1)


def matrix(rows, model, native):
    age = np.array([r["age"] for r in rows])
    hour = np.array([r["hour"] for r in rows])
    arm = np.array([r["arm"] for r in rows])
    columns = [np.ones(len(rows))]
    if model != "constant":
        columns += [age/12, np.maximum(0, age-12)/12, np.maximum(0, age-24)/12]
    if model not in ("age", "constant"):
        columns += [hour/24, (arm != "PBS").astype(float)]
    if model in SIGNALS:
        schedule, marker, delayed = SIGNALS[model]
        exposure = np.zeros(len(rows))
        for label in np.unique(arm):
            curves = native["arms"]
            relative = np.log2(np.array(curves[label][schedule][marker]) / curves["PBS"][schedule][marker])
            subset = arm == label
            exposure[subset] = signal_at(native["hours"], np.clip(relative, -8, 8), hour[subset], delayed)
        columns.append(exposure)
    return np.stack(columns, axis=1)


def coefficients(x, label, weight, positive_signal):
    def objective(beta):
        eta = x @ beta
        reg = np.r_[0., beta[1:]]
        loss = weight @ (np.logaddexp(0, eta) - label*eta) + .5*(reg@reg)
        return loss, x.T @ (weight*(expit(eta)-label)) + reg
    bounds = [(None,None)] * x.shape[1]
    if positive_signal:
        bounds[-1] = (0,None)
    fit = minimize(objective, np.zeros(x.shape[1]), bounds=bounds, jac=True, method="L-BFGS-B")
    if not fit.success:
        raise ValueError(f"Could not fit division probabilities: {fit.message}")
    return fit.x.tolist()


def fit_donor(rows, native):
    label = np.array([r["split"] for r in rows], dtype=float)
    field = np.array([r["field"] for r in rows])
    counts = {name: sum(field == name) for name in set(field)}
    weight = np.array([len(rows)/(len(counts)*counts[k]) for k in field])
    return {model: coefficients(matrix(rows,model,native),label,weight,model in SIGNALS)
            for model in ("constant","age","age_time_ligand",*SIGNALS)}


def predict(rows, native, fitted, donors):
    age = np.array([r["age"] for r in rows])
    predictions = {model: expit(matrix(rows,model,native) @ beta) for model,beta in fitted.items()}
    predictions["London_phase"] = stage_hazard(araujo_cycles(), age, 6., True)
    eligible = [r for r in donors if r["arm"] != "PBS"]
    donor_age, donor_hour, label = np.array([[r["age"],r["hour"],r["split"]] for r in eligible]).T
    field = [r["field"] for r in eligible]
    field_weight = np.array([len(field)/(len(set(field))*field.count(f)) for f in field])
    prevalence = np.average(label, weights=field_weight)
    local = []
    for row in rows:
        kernel = np.exp(-.5*((donor_age-row["age"])/3)**2 - .5*((donor_hour-row["hour"])/6)**2) * field_weight
        local.append((kernel @ label + 2*prevalence)/(kernel.sum()+2))
    predictions["matched_positive_donors"] = np.array(local)
    return predictions


def assess(rows, predictions):
    truth = np.array([r["split"] for r in rows], dtype=float)
    fields = np.array([r["field"] for r in rows])
    metrics = {}
    for name, mask in (("all",np.ones(len(rows),dtype=bool)),("adjudicated",np.array([r["resolved"] for r in rows])),
                       ("late",np.array([r["hour"]>=24 for r in rows]))):
        group = {}
        for model, prob in predictions.items():
            brier, areas = {}, {}
            for f in sorted(set(fields[mask])):
                select = (fields==f) & mask
                y, p = truth[select], prob[select]
                brier[f] = float(np.mean((y-p)**2))
                if np.unique(y).size==2:
                    areas[f] = float(auc(y,p))
            group[model] = {"brier":float(np.mean(list(brier.values()))), "field_brier":brier,
                            "field_auc":areas, "mean_auc":float(np.mean(list(areas.values()))) if areas else None}
        metrics[name] = {"cells":len({r["id"] for r,on in zip(rows,mask) if on}),"landmarks":int(mask.sum()),
                         "positive":int(truth[mask].sum()),"methods":group}
    return metrics


def locked_fold(path, train, held, sources, fields):
    saved = load(path)
    if saved.get("source_sha256") != sources or set(saved.get("folds", {})) != {held}:
        raise ValueError(f"Frozen donor sources or held ligand differ from the {train} training design")
    fold = saved["folds"][held]
    if (set(fold) != {"training_fields", "training_arm", "fitted"} or
            fold["training_arm"] != train or fold["training_fields"] != fields):
        raise ValueError(f"Frozen donor fields or training arm differ from the {train} training design")
    # Each stored vector must contain a finite coefficient for every design column.
    sizes = {"constant": 1, "age": 4, "age_time_ligand": 6, **dict.fromkeys(SIGNALS, 7)}
    fitted = fold["fitted"]
    if set(fitted) != set(sizes) or any(
            np.shape(fitted[name]) != (size,) or not np.isfinite(fitted[name]).all()
            for name, size in sizes.items()):
        raise ValueError(f"Frozen donor coefficients are incomplete for {train}")
    return fold


def run(folder, signals, training_only=None, *, fit_egf=None, fit_hgf=None):
    if training_only and (fit_egf is not None or fit_hgf is not None):
        raise ValueError("Explicit donor fits apply only when scoring")
    native = load(signals)
    source = {signals.name:sha256(signals.read_bytes()).hexdigest()}
    groups = {}
    for arm in ("PBS", "EGF", "HGF"):
        if training_only and arm not in ("PBS", training_only):
            continue
        paths = sorted(folder.glob(arm+"_*.csv"))
        if len(paths) != {"PBS":2,"EGF":3,"HGF":5}[arm]:
            raise ValueError(f"Missing expected {arm} recordings")
        groups[arm] = []
        for path in paths:
            groups[arm].extend(views(path))
            source[path.name] = sha256(path.read_bytes()).hexdigest()
    folds = {}
    for train, held in (("EGF","HGF"),("HGF","EGF")):
        if training_only and train != training_only:
            continue
        donors = groups["PBS"] + groups[train]
        fields = sorted({r["field"] for r in donors})
        if training_only:
            fold = {"fitted":fit_donor(donors, native), "training_fields":fields, "training_arm":train}
        else:
            suffix = "_tight" if signals.name.endswith("_tight.json.gz") else ""
            explicit = fit_egf if train == "EGF" else fit_hgf
            path = explicit or signals.with_name(f"rb_lineage_fit_{train.lower()}{suffix}.json.gz")
            donor_sources = {name: digest for name, digest in source.items()
                             if name == signals.name or name.startswith(("PBS_", train + "_"))}
            fold = locked_fold(path, train, held, donor_sources, fields)
            rows = groups[held]
            predictions = predict(rows,native,fold["fitted"],donors)
            fold.update(metrics=assess(rows,predictions), rows=rows,
                        predictions={m:p.tolist() for m,p in predictions.items()})
        folds[held] = fold
    return {"source_sha256":source,"folds":folds}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("lineages", "signals", "output"):
        p.add_argument(name,type=Path)
    p.add_argument("--training-only",choices=("EGF","HGF"))
    p.add_argument("--fit-egf", type=Path, help="Frozen PBS + EGF donor fit for the HGF forecast")
    p.add_argument("--fit-hgf", type=Path, help="Frozen PBS + HGF donor fit for the EGF forecast")
    args = p.parse_args()
    save(args.output, run(args.lineages,args.signals,args.training_only,fit_egf=args.fit_egf,fit_hgf=args.fit_hgf))

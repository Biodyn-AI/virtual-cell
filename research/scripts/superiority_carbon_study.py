"""Construct outcome-blind panels, freeze predictions, then evaluate held carbon labeling."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
from openpyxl import load_workbook

from external_rna_v2 import sha
from metabolic_lactate_isotope import isotope_fractions
from multitask_carbon import METABOLITES, grouped_losses, profile_distance, read_panel
from multitask_amino import AMINO
from superiority_carbon import train_bank


PANELS = {"glucose":("G", METABOLITES), "glutamine":("Q", METABOLITES), "amino":("G", AMINO),
          "compartment":("Q", {"Cit":slice(0,7), "Mal":slice(7,12)})}
SPATIAL = {"normoxia":6, "hypoxia":7}


def aliases(label):
    stripped = re.sub(r"[^A-Z0-9]", "", label.upper()).removeprefix("NCI").removesuffix("ATCC")
    return "H322" if stripped=="H322M" else stripped


def reserve_roster(source, historical):
    with (source/'Model.csv').open() as stream:
        known = {}
        for row in csv.DictReader(stream):
            patient = row["PatientID"] or row["ModelID"]
            for name in (row["CellLineName"],row["StrippedCellLineName"],row["CCLEName"].split("_")[0]):
                if name:
                    known.setdefault(aliases(name),set()).add(patient)
    occupied = set().union(*(known.get(aliases(n),set()) for n in historical))
    book = load_workbook(source/'NSCLC_tableS1.xlsx', read_only=True, data_only=True)
    names = [r[0] for r in list(book.active.values)[1:] if isinstance(r[0],str)]
    book.close()
    out,groups,unmapped = [],[],[]
    for name in names:
        if name in historical:
            continue
        patients = known.get(aliases(name),set())
        if len(patients)>1 or patients & occupied:
            continue
        if not patients:
            unmapped.append(name)
        out.append(name)
        groups.append(next(iter(patients),aliases(name)))
    return np.array(out),np.array(groups),unmapped


def spatial_profiles(folder, minutes, compounds=("Cit","Mal")):
    profiles, ids = [], []
    names = {"Cit":"citrate","Mal":"malate","aKG":"aKG"}
    for condition,file_id in SPATIAL.items():
        wb=load_workbook(folder/f"41467_2019_9352_MOESM{file_id}_ESM.xlsx",read_only=True,data_only=True)
        grid=list(wb.active.values)
        # Each half contains nine measurements and their corresponding SDs.
        for j,compartment in enumerate(("mitochondria","cytosol")):
            cols = [i for i in range(2+18*j,20+18*j) if grid[1][i]==f"{minutes} min"]
            if len(cols)!=1:
                raise ValueError(f"Unrecognized time or compartment: {condition}/{compartment}/{minutes}")
            blocks=[]
            for compound in compounds:
                rs=[r for r in grid[2:] if r[0]==names[compound]]
                if [r[1] for r in rs]!=[f"m+{i}" for i in range(len(rs))] or len(rs)<3:
                    raise ValueError("Mass index missing")
                blocks.append(isotope_fractions([[r[cols[0]] for r in rs]])[0])
            ids.append(condition+"/"+compartment)
            profiles.append(np.concatenate(blocks))
        wb.close()
    return np.array(ids),np.asarray(profiles)


def prepare(archive, folder):
    source=archive/"metabolic-lactate-flux"
    with np.load(source/"inputs.npz") as roster:
        names, groups, old_train=(roster[k] for k in ("targets","patient","pilot"))
    reserve_ids,reserve_groups,unmapped=reserve_roster(source,names)
    book=source/"NSCLC_tableS1.xlsx"
    entries={}
    for task,(tracer,blocks) in PANELS.items():
        x=read_panel(book,names,6,tracer,blocks); y=read_panel(book,names,24,tracer,blocks)
        historical_ok=np.isfinite(x).all(axis=1)&np.isfinite(y).all(axis=1)
        if task=="compartment":
            qnames,q=spatial_profiles(folder/"source",180)
            qgroups=np.array(["HeLa"]*len(q))
        else:
            qnames,qgroups=reserve_ids,reserve_groups
            q=read_panel(book,qnames,6,tracer,blocks)
        complete=np.isfinite(q).all(axis=1)
        for tag,train,query,qn,qg in [
                ("reserve",historical_ok,q[complete],qnames[complete],qgroups[complete]),
                ("previous",historical_ok & old_train,x[historical_ok & ~old_train],
                 names[historical_ok & ~old_train],groups[historical_ok & ~old_train])]:
            if tag=="previous" and task=="compartment":
                continue
            if set(groups[train]) & set(qg) or not len(qn):
                raise ValueError(f"Overlapping or empty cell families in {tag}/{task}")
            path=folder/f"{tag}_{task}_inputs.npz"
            np.savez_compressed(path,x=x[train],y=y[train],groups=groups[train],train_ids=names[train],
                                q=query,query_ids=qn,query_groups=qg)
            entries[tag+"_"+task] = dict(input_sha256=sha(path),train_rows=int(train.sum()),
                                         train_families=len(set(groups[train])),query=qn.tolist(),unmapped_reserve=unmapped)
    (folder/"input_roster.json").write_text(json.dumps(entries,indent=2)+"\n")


def freeze(folder):
    receipt={}
    for panel,r in json.loads((folder/"input_roster.json").read_text()).items():
        src=folder/(panel+"_inputs.npz")
        if sha(src)!=r["input_sha256"]:
            raise ValueError("Inputs changed after freezing membership")
        task=panel.split("_",1)[1]
        with np.load(src) as a:
            bank,settings=train_bank(a["x"],a["y"],a["groups"],a["q"],PANELS[task][1])
            path=folder/(panel+"_forecasts.npz")
            np.savez_compressed(path,ids=a["query_ids"],groups=a["query_groups"],**bank)
        receipt[panel]=dict(forecast_sha256=sha(path),fit=settings)
        print(panel,len(bank),flush=True)
    (folder/"forecast_seal.json").write_text(json.dumps(receipt,indent=2)+"\n")


def score(archive,folder):
    receipt=json.loads((folder/"forecast_seal.json").read_text())
    out={}
    for panel,r in receipt.items():
        tag,task=panel.split("_",1);tracer,blocks=PANELS[task]
        path=folder/(panel+"_forecasts.npz")
        if sha(path)!=r["forecast_sha256"]:
            raise ValueError("Forecast hash mismatch")
        with np.load(path) as a:
            names=a["ids"];groups=a["groups"]
            if task=="compartment":
                ids,y=spatial_profiles(folder/"source",720)
                y=y[[list(ids).index(n) for n in names]]
            else:
                y=read_panel(archive/"metabolic-lactate-flux/NSCLC_tableS1.xlsx",names,24,tracer,blocks)
            valid=np.isfinite(y).all(axis=1)
            y,names,groups=y[valid],names[valid],groups[valid]
            bank={k:a[k][valid] for k in a.files if k not in ("ids","groups")}
        # Observations from both HeLa compartments and oxygen states share one cell origin.
        loss={k:grouped_losses(groups,profile_distance(v,y,blocks))[1].mean(axis=1) for k,v in bank.items()}
        scores={k:float(v.mean()) for k,v in loss.items()}
        candidate="carbon_pool_stack"
        alternatives=[k for k in bank if k!=candidate]
        best=min(alternatives,key=scores.get)
        gain=scores[best]-scores[candidate]
        comparisons={}
        n=len(set(groups))
        if n>1:
            rng=np.random.default_rng(20261206)
            draws=rng.integers(n,size=(10000,n))
            boot=np.stack([loss[k][draws].mean(axis=1) for k in alternatives]).min(axis=0)-loss[candidate][draws].mean(axis=1)
            comparisons["ci95_reselect"]=np.quantile(boot,[.025,.975]).tolist()
            comparisons["ci9875_reselect"]=np.quantile(boot,[.00625,.99375]).tolist()
            perm_scores=[]
            for _ in range(399):
                order=rng.permutation(len(groups))
                while (groups[order]==groups).any():
                    order=rng.permutation(len(groups))
                perm_scores.append(grouped_losses(groups,profile_distance(bank[candidate][order],y,blocks))[1].mean())
            comparisons["identity_gain"]=float(np.mean(perm_scores)-scores[candidate])
        np.savez_compressed(folder/(panel+"_evaluation.npz"),ids=names,groups=groups,truth=y,**bank)
        out[panel]=dict(rows=len(y),independent_families=n,scores=scores,best_competitor=best,gain=gain,
                        relative_gain=gain/scores[best],compared=comparisons,
                        candidate_by_row=dict(zip(names,profile_distance(bank[candidate],y,blocks).mean(axis=1))))
    (folder/"scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","freeze","score"))
    p.add_argument("folder",type=Path);p.add_argument("--archive",type=Path)
    a=p.parse_args()
    if a.stage=="freeze":
        freeze(a.folder)
    else:
        (prepare if a.stage=="prepare" else score)(a.archive,a.folder)

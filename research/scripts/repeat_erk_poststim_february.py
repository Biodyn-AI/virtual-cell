"""Issue and score the fixed 39-method bank on the distinct February Harvard acquisition."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from repeat_erk_poststim import issue_features
from repeat_erk_poststim_harvard import linked_endpoint, physical_cells
from repeat_erk_poststim_harvard_score import compare
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz

SOURCE_SHA = "dbc18ecc56d8a68bce0efbb1c244d4763d4434ca80667a5da40554ddd21f4609"
LANDMARKS = np.array([15, 30, 45, 90])


def native_field_clock(times, onset):
    clock = np.array(sorted(times))
    relative = clock-onset
    indices = np.abs(relative[:, None] - LANDMARKS).argmin(axis=0)
    if np.any(np.diff(indices) <= 0) or np.any(np.abs(relative[indices]-LANDMARKS)>4):
        return None
    return clock[indices].tolist()


def linked_measurements(rows):
    if not rows:
        return {}, 0
    # Source IDs are well-specific. Keep every independently deposited ancestry member.
    ids, x, y, signal = zip(*sorted(rows), strict=True)
    physical, conflicts = physical_cells(np.column_stack((x, y)), signal)
    return {xy:(value,tuple(sorted({ids[i] for i in indices})))
            for xy,(value,indices) in physical.items()}, conflicts


def load_frames(stage, include_endpoint=False):
    path = stage/"140215_SCdyn_rev1.csv"
    if digest(path) != SOURCE_SHA:
        raise ValueError("Original February source checksum differs")
    conditions, clocks = defaultdict(set), defaultdict(set)
    with path.open() as stream:
        for record in csv.DictReader(stream):
            well = record["Well"]
            conditions[well].add((record["Date"], record["Cell line"], record["Ligand"],
                                  float(record["Ligand dose [ng/ml]"]), float(record["Ligand time [min]"])))
            clocks[well].add(float(record["Readout time [min]"]))
    registered, selected = {}, {}
    for well in sorted(conditions, key=int):
        if len(conditions[well]) != 1:
            raise ValueError("Conflicting original well metadata")
        date, cell, ligand, dose, onset = next(iter(conditions[well]))
        if date != "20140215":
            raise ValueError("Unexpected acquisition date")
        clock = native_field_clock(clocks[well], onset)
        registered[well] = dict(cell=cell, ligand=ligand, dose=dose, onset=onset, times=clock)
        if cell!="MCF10A" or ligand not in ("EGF","BTC") or dose<=0:
            registered[well]["excluded"] = "Cell, ligand or dose outside the registered cohort"
        elif clock is None:
            registered[well]["excluded"] = "A native time point falls outside the four-minute tolerance"
        else:
            selected[well] = clock[:4 if include_endpoint else 3]
    rows = defaultdict(list)
    with path.open() as stream:
        for record in csv.DictReader(stream):
            well, minute = record["Well"], float(record["Readout time [min]"])
            if well in selected and minute in selected[well]:
                ids = int(record["Cell ID"])
                nums = [float(record[n]) if record[n].strip() else np.nan for n in ("X","Y","Cytosol EKAREV")]
                rows[well, minute].append((ids, *nums))
    fields = {well:[linked_measurements(rows[well,t]) for t in measured] for well,measured in selected.items()}
    if not fields:
        raise ValueError("No qualified February field")
    return registered, fields


def objects(field, well):
    for (x,y), (_, traces) in field.items():
        yield well+"/"+float(x).hex()+"/"+float(y).hex(), ",".join(map(str,traces))


def issue(root):
    folder = root/"metadata/harvard_february"
    registered, fields = load_frames(folder)
    codes, ancestors, groups, features = [], [], [], []
    for well, frames in fields.items():
        info = registered[well]
        values = [[v[0] for v in group.values()] for group,_ in frames]
        keys, x = issue_features(*values, info["ligand"], info["dose"], 0)
        if not np.array_equal(keys,np.arange(len(values[-1]))):
            raise ValueError("Physical enrollment and prediction rows differ")
        info["early_positions"] = [len(v) for v in values]
        info["conflicts"] = [c for _,c in frames]
        for key, traces in objects(frames[-1][0], well):
            codes.append(key)
            ancestors.append(traces)
            groups.append(well)
        features.append(x)
    packet, tracked = folder/"masked.npz", folder/"tracking.npz"
    with np.load(root/"poststim/historical_native.npz",allow_pickle=False) as history:
        save_npz(packet,dict(x=history["x"],y=history["y"],groups=history["groups"],query_x=np.vstack(features),ids=np.array(codes)))
    save_npz(tracked,dict(ids=np.array(codes),fields=np.array(groups),trace_ids=np.array(ancestors)))
    save_json(folder/"masked.json",dict(source=SOURCE_SHA,packet=digest(packet),tracks=digest(tracked),
              protocol=digest(folder/"registered_plan.md"),fields=registered))


def review(root, restored):
    folder = root/"metadata/harvard_february"
    original = json.loads((folder/"masked.json").read_text())
    issued = json.loads((folder/"predictions.json").read_text())
    if (digest(restored/"metadata/harvard_february/predictions.npz") != issued["sha256"]
        or digest(folder/"predictions.npz") != issued["sha256"] or issued["methods"] != 39
        or digest(folder/"registered_plan.md") != original["protocol"]
        or digest(folder/"tracking.npz") != original["tracks"]
        or digest(folder/"masked.npz") != original["packet"] or issued["packet_sha256"] != original["packet"]):
        raise ValueError("Joint February issue or restoration is incomplete")
    registered, measure = load_frames(folder, include_endpoint=True)
    with (np.load(folder/"tracking.npz") as tracked, np.load(folder/"predictions.npz") as bank,
          np.load(folder/"masked.npz") as packet):
        ids, fields = tracked["ids"], tracked["fields"]
        if not np.array_equal(ids,bank["labels"]) or not np.array_equal(ids,packet["ids"]):
            raise ValueError("Physical forecast rows differ")
        truth, status = np.full(len(ids),np.nan), np.full(len(ids),"",dtype="U12")
        forecasts, names, iqr = bank["values"], bank["names"].tolist(), packet["query_x"][:,4]
        for well, frames in measure.items():
            if registered[well]["times"] != original["fields"][well]["times"]:
                raise ValueError("Original source clock differs")
            rows = np.flatnonzero(fields == well)
            for i, (key, traces) in zip(rows,objects(frames[-2][0],well),strict=True):
                if ids[i] != key or tracked["trace_ids"][i] != traces:
                    raise ValueError("Early physical cells or source identities changed")
                value, reason = linked_endpoint(tuple(map(int,traces.split(","))),frames[-1][0])
                truth[i], status[i] = np.log2(value) if reason=="unique" else np.nan, reason
    p=folder/"held_observations.npz"
    save_npz(p,dict(ids=ids, observed_log2_erk_fret=truth, link_status=status))
    report=compare(truth,fields,forecasts,names,iqr,status)
    subset=np.array([registered[f]["ligand"]=="BTC" and registered[f]["dose"]==100 for f in fields])
    stratum=compare(truth[subset],fields[subset],forecasts[subset],names,iqr[subset],status[subset]) if subset.any() else None
    save_json(folder/"held_scores.json",dict(predictions=issued["sha256"],observations=digest(p),scores=report,btc_100=stratum))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--restored",type=Path)
    a=cli.parse_args()
    if a.restored is None:
        issue(a.root)
    else:
        review(a.root,a.restored)

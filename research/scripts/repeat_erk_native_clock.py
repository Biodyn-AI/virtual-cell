"""Form a time-limited, equal-input ERK query in native Baltimore and Bern preparations."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import mmap
from pathlib import Path
import zipfile

import numpy as np
from repeat_erk_baltimore_layout import matrix
from repeat_erk_poststim import issue_features
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz

MINUTES = (15, 30, 45, 90)
BALTIMORE_ORIGINAL = "ed885f011e8b1591ad72a089017908f9cc3b92982a8994dda4654a377fb9ef51"
BALTIMORE_DECODED = "1806327bc499da77b6ea58a57fdf3c9f59611b5c94fdff04675c0edfcd4797d2"


def original_objects(records):
    objects = {}
    for key, track, value in records:
        if np.isfinite(value) and value > 0:
            if key == "0" or key in objects:
                raise ValueError("Invalid or repeated physical cell with a measured reporter")
            objects[key] = (track,value)
    return objects


def paired_truth(issue, end):
    early_counts = Counter(track for track,_ in issue.values())
    late_counts = Counter(track for track,_ in end.values())
    future = {track:value for track,value in end.values()}
    truth, reasons = {}, {}
    for key,(track,_) in issue.items():
        valid = track.lower() not in ("nan","na","","-1","0")
        reason = "unobserved"
        if valid and (early_counts[track]>1 or late_counts[track]>1):
            reason = "ambiguous"
        elif valid and late_counts[track]==1:
            reason = "unique"
        truth[key] = float(np.log2(future[track])) if reason=="unique" else np.nan
        reasons[key] = reason
    return truth, reasons


def baltimore(root, minutes):
    source=root/"sources/Baltimore"
    layout=source/"original_payload.mat5"
    if digest(source/"inputs.mat")!=BALTIMORE_ORIGINAL or digest(layout)!=BALTIMORE_DECODED:
        raise ValueError("Original Baltimore acquisition or decoded source changed")
    fields, conditions = {}, {}
    with layout.open("rb") as stream, mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ) as buf:
        _,_,_,groups=matrix(buf,0)
        for group,(_,properties) in groups.items():
            if group.startswith("Adam17ko_"):
                continue
            def values(name):
                shape,(tag,length,pos)=properties[name]
                dtype=np.dtype({2:"u1",4:"<u2",9:"<f8"}[tag])
                if int(np.prod(shape))*dtype.itemsize!=length:
                    raise ValueError("Incorrect MATLAB storage dimensions")
                return np.ndarray(shape,dtype=dtype,buffer=buf,offset=pos,order="F")
            positions, ids = values("Pos").ravel().copy(),values("CellId").ravel().copy()
            native=values("ERKAct")
            if native.shape!=(len(ids),156) or len(set(zip(positions,ids,strict=True)))!=len(ids):
                raise ValueError("Incomplete original Baltimore row identity")
            for pos in np.unique(positions):
                field=f"Baltimore/{group}/{pos}"
                conditions[field]=group
                rows=np.flatnonzero(positions==pos)
                fields[field]={minute:original_objects((str(ids[i]),str(ids[i]),v)
                               for i,v in zip(rows,native[rows,minute//5],strict=True)) for minute in minutes}
            del native
    if len(conditions)!=14:
        raise ValueError("Expected 14 parent-line optical fields")
    return fields,conditions


def bern(root, minutes):
    date="2020-01-28_MCF10A-WT"
    cert=json.loads((root/"metadata"/f"bern_physical_clocks_{date}.json").read_text())
    path=root/"sources/Bern/data"/(date+".zip")
    if digest(path)!=cert["sha256"] or cert["frequency_minutes"]!=5.:
        raise ValueError("Bern raw source or original cadence differs")
    treatments={row["Position"]:row["Inhibitor_1"]+"+"+row["Inhibitor_2"] for row in cert["conditions"]}
    records=defaultdict(list)
    index_to_time={minute//5:minute for minute in minutes}
    with zipfile.ZipFile(path) as a,a.open(cert["original_table"]) as member,gzip.open(member,"rt",newline="") as stream:
        table=csv.reader(stream)
        header=next(table)
        time,pos,obj,track,nuc,cyt=[header.index(k) for k in ("Image_Metadata_T","Image_Metadata_Site","ObjectNumber",
            "track_id","objNuclei_Intensity_MeanIntensity_imKTR","objCytoRing_Intensity_MeanIntensity_imKTR")]
        for row in table:
            minute=index_to_time.get(int(row[time]))
            if minute is None:
                continue
            n=float(row[nuc]) if row[nuc] not in ("","NA") else np.nan
            c=float(row[cyt]) if row[cyt] not in ("","NA") else np.nan
            ratio=c/n if n>0 and c>0 else np.nan
            records[row[pos],minute].append((row[obj],row[track],ratio))
    fields,conditions={},{}
    for pos in sorted({p for p,t in records}):
        f=f"Bern/{treatments[pos]}/{pos}"
        fields[f]={t:original_objects(records[pos,t]) for t in minutes}
        conditions[f]=treatments[pos]
    if len(fields)!=9:
        raise ValueError("Expected nine measured Bern fields")
    return fields,conditions


def issue(root):
    folder=root/"clocked"
    data, groups=baltimore(root,MINUTES[:3])
    cells, other=bern(root,MINUTES[:3])
    data.update(cells)
    groups.update(other)
    ids,fields,tracks,matrices=[],[],[],[]
    registered={}
    for field,times in sorted(data.items()):
        ordered=[sorted(times[t]) for t in MINUTES[:3]]
        vals=[[times[t][key][1] for key in keys] for t,keys in zip(MINUTES,ordered)]
        rows,x=issue_features(*vals,None,None,None)
        if not np.array_equal(rows,np.arange(len(vals[-1]))) or np.any(x[:,5:]):
            raise ValueError("Missing or leaking receiving input")
        registered[field]={"condition":groups[field],"early_counts":list(map(len,vals))}
        for key in ordered[-1]:
            ids.append(field+"/"+key)
            tracks.append(times[45][key][0])
            fields.append(field)
        matrices.append(x)
    packet,tracked=folder/"masked.npz",folder/"tracking.npz"
    with np.load(root/"poststim/historical_native.npz") as hist:
        save_npz(packet,{"x":hist["x"],"y":hist["y"],"groups":hist["groups"],"query_x":np.vstack(matrices),"ids":np.array(ids)})
    save_npz(tracked,dict(ids=np.array(ids),fields=np.array(fields),tracks=np.array(tracks)))
    save_json(folder/"masked.json",dict(fields=registered,packet=digest(packet),tracking=digest(tracked),
              protocol=digest(folder/"registered_plan.md"),early_minutes=MINUTES[:3]))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    issue(cli.parse_args().root)

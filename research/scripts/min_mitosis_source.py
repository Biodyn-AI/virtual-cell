"""Read witnessed MCF10A births, divisions and observation ends from the Min and Spencer data."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from lineage_clock import save
from rb_lineage_division import AGES

FRAMES_PER_HOUR = 5
# Figure S1BC source Readme.txt supplies the order of the two daughter branches.
MANUAL_PARENT = {2:1,9:1,3:2,6:2,10:9,13:9,4:3,5:3,7:6,8:6,11:10,12:10,14:13,15:13}


def manual_table(matrix, field):
    if matrix.ndim!=2 or matrix.shape[1]!=16:
        raise ValueError("Expected 16 columns per manual lineage row")
    labeled=matrix[matrix[:,0]>0,0]
    if len(np.unique(labeled))!=len(labeled):
        raise ValueError("Expected one unique lineage per 16-column row")
    rows, cycles, unusable = [], [], []
    for index,record in enumerate(matrix,1):
        # Some WT records omit the author ID. Each physical row is a separate
        # recorded tree; a row-specific key preserves these unknown identities.
        lineage=int(record[0]) if record[0] else f"unlabeled_row_{index}"
        for child,parent in sorted(MANUAL_PARENT.items()):
            birth, division = record[parent],record[child]
            if not division:
                continue
            if birth<=0 or division<=birth:
                unusable.append([lineage,parent,child,int(birth),int(division)])
                continue
            duration=(int(division)-int(birth))/FRAMES_PER_HOUR
            cycles.append(duration)
            grandmother=MANUAL_PARENT.get(parent)
            maternal=(int(birth)-int(record[grandmother]))/FRAMES_PER_HOUR if grandmother and 0<record[grandmother]<birth else None
            for age in AGES:
                if age < duration:
                    rows.append({"field":field,"id":f"{field}/{lineage}/{child}","family":f"{field}/{lineage}",
                                 "age":age,"birth":int(birth),"mother_hours":maternal,"resolved":True,
                                 "split":duration<=age+6})
    return {"completed_hours":cycles,"rows":rows,"families":len(matrix),"missing_lineage_ids":len(matrix)-len(labeled),"unusable_links":unusable}


def cdk2_at(trace, birth, now):
    # Source frames are one-based. Five preceding observed 12-minute samples
    # form the reporter window; at least three finite values are required.
    recent=np.asarray(trace).ravel()[max(birth-1,now-5):now]
    finite=recent[np.isfinite(recent)]
    return float(np.median(finite)) if len(finite)>=3 else None


def characterized_movie(tracks, field, checked=()):
    last_frame=max(int(c.trace_end) for c in tracks)
    births, divisions = {}, {}
    # Both daughters and the mother must exist as adjacent, reciprocal records.
    for mother, c in enumerate(tracks,1):
        ids=np.asarray(c.daughter,dtype=int).ravel()
        if len(ids)!=2 or ids[0]==ids[1] or min(ids)<=0 or max(ids)>len(tracks):
            continue
        when=int(c.last_mito)
        if when!=int(c.trace_end)+1 or when>last_frame:
            continue
        siblings=[tracks[i-1] for i in ids]
        if all(int(x.mother)==mother and int(x.first_mito)==when and int(x.trace_start)==when for x in siblings):
            births.update((int(i),(when,mother)) for i in ids)
            divisions[mother]=when
    rows, durations, outcomes = [], [], []
    incomplete_landmarks=0
    checked_cycles=[]
    for ident,(birth,mother) in sorted(births.items()):
        cell=tracks[ident-1]
        stop=int(cell.trace_end)
        division=divisions.get(ident)
        root=mother
        while root in births:
            root=births[root][1]
        maternal=(birth-births[mother][0])/FRAMES_PER_HOUR if mother in births else None
        if division and ident in checked:
            checked_cycles.append((division-birth)/FRAMES_PER_HOUR)
        stop_clock=division or min(stop+1,last_frame)
        durations.append((stop_clock-birth)/FRAMES_PER_HOUR)
        outcomes.append("division" if division else "censored" if stop>=last_frame else "loss")
        pixels=np.asarray(cell.raw)
        if pixels.ndim!=2 or len(pixels)<stop:
            raise ValueError("Missing raw observation mask in a daughter trace")
        for age in AGES:
            now=birth+age*FRAMES_PER_HOUR
            future=now+6*FRAMES_PER_HOUR
            if now>stop or future>last_frame:
                continue
            if not np.isfinite(pixels[now-1,0]):
                incomplete_landmarks+=1
                continue
            success=bool(division and now<division<=future)
            rows.append({"field":field,"id":f"{field}/{ident}","family":f"{field}/{root}",
                         "age":age,"birth":birth,"mother_hours":maternal,"split":success,"checked":ident in checked,
                         "cdk2":cdk2_at(getattr(cell,"cdk2_trace",[]),birth,now),
                         "resolved":bool(success or (future<=stop and np.isfinite(pixels[future-1,0])))})
    return {"checked_complete_hours":checked_cycles,"checked_ids":len(checked),
            "frames":last_frame,"tracks":len(tracks),"known_births":len(births),"native_binary_splits":len(divisions),
            "hours_at_end":durations,"event_at_end":outcomes,"rows":rows,"missing_position_at_origin":incomplete_landmarks}


def read_member(file):
    if file.name.startswith("cellinfo_"):
        tracks=loadmat(file,squeeze_me=True,struct_as_record=False,variable_names=["cells"])["cells"]
        manual=file.with_name(file.stem[len("cellinfo_"):]+"manual_IMT.mat")
        markers=loadmat(manual,squeeze_me=True)["valid_cellid"]
        checked=set(map(int,np.asarray(markers).ravel()))
        if min(checked)<1 or max(checked)>len(tracks):
            raise ValueError("Invalid manually verified cell identifier")
        out=characterized_movie(tracks,file.stem,checked)
        out["manually_checked_mat_sha256"]=sha256(manual.read_bytes()).hexdigest()
    elif file.name.startswith("IMT_"):
        out=manual_table(loadmat(file,variable_names=[file.stem])[file.stem],file.stem)
    else:
        raise ValueError("Unrecognized Min member")
    out["mat_sha256"]=sha256(file.read_bytes()).hexdigest()
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("member",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    save(args.output,read_member(args.member))

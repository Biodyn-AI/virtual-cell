"""Independently replay published clocks with openpyxl, then recompute each date's full field."""
import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
import zipfile
import numpy as np


def review_binned_proportion(survival, wait, event):
    previous=1.
    for boundary, probability in zip((2,4,6),survival):
        if event and wait<=boundary:
            return previous-probability
        if not event and wait<boundary:
            return previous
        previous=probability
    return previous


def physical_events(folder, raw):
    from openpyxl import load_workbook
    early = list(csv.DictReader((folder/"source/early.csv").open()))
    admin = {"0017":96,"0019":113,"0021":104,"0035":106,"0045":96,"0047":105,"0063":107,"0064":96}
    adult = {int(r["id"].rsplit("row",1)[1]): r for r in early if r["site"]=="Paris adult"}
    yale = {r["id"][5:]:r for r in early if r["site"]=="Yale"}
    out={}
    original=raw/"Paris_Donada_19706438.zip"
    with zipfile.ZipFile(original) as packed:
        book=load_workbook(io.BytesIO(packed.read(next(n for n in packed.namelist() if n.endswith(".xlsx")))),
                           data_only=True,read_only=True)
    for num,row in enumerate(book["Incucyte"].iter_rows(values_only=True),1):
        if num not in adult:
            continue
        r=adult[num]
        state,well,birth,a,b=row[:5]
        if state!=r["state"] or row[10]!=r["group"] or "/"+str(well)+"/" not in r["id"]:
            raise ValueError("Paris physical well mismatch")
        cutoff=admin[r["group"][-4:]]
        splits=sorted(float(t) for t in (a,b) if isinstance(t,(float,int)) and birth<t<cutoff)
        if not splits or abs(splits[0]-float(r["decision_hour"]))>1e-8:
            raise ValueError("Unwitnessed Paris decision")
        out[r["id"]]=(len(splits)>1, (splits[1] if len(splits)>1 else cutoff)-splits[0])
    book.close()
    book=load_workbook(raw/"41598_2022_19013_MOESM3_ESM.xlsx", read_only=True,data_only=True)
    sheet=iter(book["Master Sheet"].iter_rows(values_only=True))
    names=next(sheet); fields=defaultdict(list)
    for item in sheet:
        movie=item[1];gen=item[3]
        if movie in yale and gen in (2,3):
            fields[movie].append(dict(zip(names,item)))
    book.close()
    for movie,family in fields.items():
        sisters=[s for s in family if s["Generation"]==2]
        native=[]
        for s in sisters:
            marked=all(any((s[c] or 0)>0 for c in keys)
                       for keys in (("R.D1","G.D1","B.D1"), ("R.D2","G.D2","B.D2")))
            birth_frames=[t["First Time"] for t in family if t["Generation"]==3 and t["First Frame"]==s["Last Frame"]+1]
            last=s["Last Time"]
            candidate=max(birth_frames) if marked and len(birth_frames)==2 and all(isinstance(z,(int,float)) for z in birth_frames) else None
            if candidate is not None and (not isinstance(last,(int,float)) or not 0<candidate-last<=2.02
                                         or candidate-min(birth_frames)>=.02):
                candidate=None
            native.append((s["Last Frame"],last,candidate))
        native.sort(key=lambda c:(c[2] is None,c[0]))
        first=native[0][2]
        r=yale[movie]
        if first is None or abs(first-float(r["decision_hour"]))>1e-8:
            raise ValueError(f"Unwitnessed Yale original split: {movie}")
        _,end,other=native[1]
        event=other is not None and other>first
        wait=other-first if event else max(0,end-first) if isinstance(end,(float,int)) else 0
        out[r["id"]]=(event,wait)
    return early,out


def check(folder, raw, expected):
    digest=hashlib.sha256((folder/"f42_joint_numeric_seal.json").read_bytes()).hexdigest()
    if digest!=expected:
        raise ValueError("No matching signed forecast")
    early,truth=physical_events(folder,raw)
    released={r["id"]:r for r in csv.DictReader((folder/"source/held.csv").open())}
    if set(truth)!=set(released):raise ValueError("Original source roster differs")
    for k,(event,wait) in truth.items():
        r=released[k]
        if int(r["event"])!=event or abs(float(r["wait"])-wait)>1e-8:
            raise ValueError(f"Incorrect source event or right censor for {k}")
    scores=json.loads((folder/"scores.json").read_text())
    recovered=defaultdict(dict)
    with np.load(folder/"forecasts.npz") as bank:
        ids=bank["ids"].tolist();methods=bank["names"].tolist();s=bank["survival"]
        if ids!=[r["id"] for r in early]:raise ValueError("Prediction roster order changed")
        for site in ("Paris adult","Yale"):
            for day in sorted({r["group"] for r in early if r["site"]==site}):
                ix=[i for i,r in enumerate(early) if r["site"]==site and r["group"]==day]
                if not any(truth[ids[i]][0] or truth[ids[i]][1]>=2 for i in ix):
                    continue
                actual=scores["sites"][site]["censored_log_6h"]["date_errors"][day]
                maximum_error=0.
                for j,name in enumerate(methods):
                    original=[review_binned_proportion(s[j,i],truth[ids[i]][1],truth[ids[i]][0]) for i in ix]
                    independent=float(-np.log(np.clip(original,1e-6,1)).mean())
                    maximum_error=max(maximum_error,abs(independent-actual[name]))
                if maximum_error>1e-10:raise ValueError(f"Independent {site}/{day} errors differed")
                recovered[site][day]={"original_families":len(ix),"all_methods":len(methods),
                                       "max_absolute_score_difference":maximum_error}
    return {"seal_sha256":digest,"verified_issued":len(early),"native_rows":len(truth),
            "held_sha256":hashlib.sha256((folder/"source/held.csv").read_bytes()).hexdigest(),
            "date_groups":recovered}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("raw",type=Path)
    p.add_argument("authorized");args=p.parse_args()
    print(json.dumps(check(args.folder,args.raw,args.authorized),indent=2,sort_keys=True,allow_nan=False))

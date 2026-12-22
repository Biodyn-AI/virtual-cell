"""Test the frozen Clemson fate model against gold-annotated HeLa tracks in a different laboratory."""
import argparse
from hashlib import sha256
import io
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from scipy.special import expit, logit

from division_intervals_ctc import LAST, MOVIES, lineage, read_table
from lfct_growth_model import step_table
from lfct_spatial_continuous import FAMILIES, fitted_probs, logistic_fit
from lfct_spatial_model import METHODS, digest, event_rates
from lfct_spatial_score import auc
from lineage_clock import load, save


ARCHIVE_SHA = "35dd99d58e071aba0b03880128d920bd1c063783cc280f9531fbdc5be614c82e"
RELEASE_SHA = "fa744e0aca44a2b396e8691577b5affb16c415069b7aab73e9b3928163b6d59e"


def pixel_size(tags):
    if int(tags.get(296,0)) != 3 or not np.isclose(float(tags[282]),float(tags[283])) or float(tags[282]) <= 0:
        raise ValueError("Expected original TIFF resolution in pixels per centimetre along both axes")
    return 1.e4/float(tags[282])


def extract(source):
    from PIL import Image
    payload = sys.stdin.buffer.read() if source=="-" else Path(source).read_bytes()
    if sha256(payload).hexdigest()!=ARCHIVE_SHA:
        raise ValueError("Unexpected CTC archive checksum")
    fields = {}
    with ZipFile(io.BytesIO(payload)) as z:
        for movie in MOVIES:
            tracks = read_table(z,movie)
            rd = lineage(tracks)
            rows = []
            previous = {}
            for t in range(LAST+1):
                stem = f"Fluo-N2DL-HeLa/{movie}"
                with Image.open(io.BytesIO(z.read(f"{stem}/t{t:03}.tif"))) as img:
                    scale = pixel_size(img.tag_v2)
                    w,h = img.size
                with Image.open(io.BytesIO(z.read(f"{stem}_GT/TRA/man_track{t:03}.tif"))) as labels:
                    if labels.size!=(w,h):
                        raise ValueError("Marker coordinates disagree with the microscope image")
                    lab = np.array(labels)
                y,x = np.nonzero(lab)
                ids = lab[y,x].astype(int)
                n = np.bincount(ids)
                cx,cy = np.bincount(ids,weights=x),np.bincount(ids,weights=y)
                live = np.flatnonzero(n)
                if set(live)!={key for key,(a,b,_) in tracks.items() if a<=t<=b}:
                    raise ValueError("Missing gold nuclei or extra identities")
                d = {}
                for cell in live:
                    px,py = cx[cell]/n[cell]+.5,cy[cell]/n[cell]+.5
                    d[cell] = min(px,w-px,py,h-py)*scale
                    if t==LAST:
                        continue
                    history = rd[cell]
                    age = 2*(t-history["start"])
                    outcome = 0 if history["end"]>t else (1 if history["event"]==t+1 else 2)
                    # At 30-minute sampling the displacement per quarter-hour is half the previous step.
                    motion = np.tanh((previous[cell]-d[cell])/10.) if cell in previous else 0.
                    rows.append([t,int(cell),int(history["known_birth"]),age,d[cell],motion,outcome])
                previous = d
            fields[movie] = {"pixel_um":scale, "shape_px":[w,h], "rows": rows}
    return {"source_sha256":ARCHIVE_SHA, "interval_hours":.5,"fields":fields}


def combine(p,q,next_p,next_q):
    remaining = 1.-p-q
    return p+remaining*next_p, q+remaining*next_q


def arrays(rows):
    _,_,born,age,d,motion,y = rows.T
    return born.astype(int),age.astype(int),d,motion,y.astype(int)


def clemson(rows, locked, method):
    born,age,d,motion,_ = arrays(rows)
    folds = []
    for row in locked["fields"].values():
        if method.startswith("band_"):
            def predict(a):
                return event_rates(row["coarse"],method[5:],(d<=20).astype(int),born,a)
        else:
            def predict(a):
                return fitted_probs(row["fine"],method,d,motion,born,a)
        folds.append(combine(*predict(age),*predict(age+1)))
    return np.mean(folds,axis=0)


def half_clock(born,age):
    table=step_table(.25,385)
    return np.clip(1.-(1.-table[born,age])*(1.-table[born,age+1]),1.e-5,1.-1.e-5)


def receiving(train, test):
    born,age,d,m,y = arrays(train)
    div_rate = (sum(y==1)+.5)/(len(y)+1)
    div = logistic_fit([logit(half_clock(born,age))-logit(div_rate)],y==1,[logit(div_rate),1],[(-18,4),(0,2)])
    nondiv = y!=1
    end_rate = (sum(y==2)+.5)/(sum(nondiv)+1)
    pos = np.log1p(d[nondiv]/5)
    end = logistic_fit([pos],y[nondiv]==2,[logit(end_rate),0],[(-18,8),(-12,0)])
    directional = logistic_fit([pos,m[nondiv]],y[nondiv]==2,[*end,0],[(-18,8),(-12,0),(0,8)])
    born,age,d,m,_ = arrays(test)
    pred = {}
    for method in FAMILIES:
        p = (expit(div[0]+div[1]*(logit(half_clock(born,age))-logit(div_rate)))
             if "stage" in method else np.full(len(d),div_rate))
        position = np.log1p(d/5)
        if "motion" in method:
            a,b,c = directional
            q = expit(a+b*position+c*m)
        elif "edge" in method:
            q = expit(end[0]+end[1]*position)
        else:
            q = end_rate
        pred[method] = (p,(1.-p)*q)
    return pred


def metrics(y,p,q):
    terminal = y!=0
    is_end = y[terminal]==2
    prob = (q/(p+q))[terminal]
    vals = np.array([1.-p-q,p,q]).T
    return {"terminal_auc":auc(is_end,prob),"ending_auc":auc(y==2,q),"division_auc":auc(y==1,p),
            "terminal_logloss":float(-np.mean(np.log(np.maximum(1.e-15,np.where(is_end,prob,1.-prob))))),
            "all_logloss":float(-np.mean(np.log(np.maximum(1.e-15,vals[np.arange(len(y)),y]))))}


def score(measurement, release):
    if digest(release)!=RELEASE_SHA:
        raise ValueError("Clemson forecast checksum differs")
    locked,obs = load(release),load(measurement)
    if obs["source_sha256"]!=ARCHIVE_SHA:
        raise ValueError("Unexpected annotated movie source")
    tables = {k:np.array(v["rows"]) for k,v in obs["fields"].items()}
    fields = {}
    for movie in MOVIES:
        rows = tables[movie]
        held = rows[rows[:,0]>=48]
        _,_,d,_,y = arrays(held)
        preds = {"clemson_"+m:clemson(held,locked,m) for m in (*FAMILIES,*["band_"+m for m in METHODS])}
        other = "01" if movie=="02" else "02"
        for name,train in (("other_movie",tables[other]),("own_first_day",rows[rows[:,0]<48])):
            preds.update({name+"_"+m:pred for m,pred in receiving(train,held).items()})
        measures = {k:metrics(y,*v) for k,v in preds.items()}
        measures["raw_distance"] = {"terminal_auc":auc(y[y!=0]==2,-d[y!=0]),"ending_auc":auc(y==2,-d)}
        fields[movie] = {"by_zone":[[int(sum(((d<=20)==z)&(y==e))) for e in (0,1,2)] for z in (False,True)],
                         "held_transitions":len(y), "metrics":measures}
    macro = {}
    for name,row in fields["01"]["metrics"].items():
        macro[name] = {k:float(np.mean([v["metrics"][name][k] for v in fields.values()])) for k in row}
    return {"measurement_sha256":digest(measurement),"clemson_sha256":RELEASE_SHA,"fields":fields,"macro":macro}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    p=sub.add_parser("extract")
    p.add_argument("archive",help="Original CTC archive, or '-' for standard input")
    p.add_argument("output",type=Path)
    p=sub.add_parser("score")
    for arg in ("measurement","release","output"):
        p.add_argument(arg,type=Path)
    args=parser.parse_args()
    obj=extract(args.archive) if args.action=="extract" else score(args.measurement,args.release)
    save(args.output,obj)
    print(digest(args.output))

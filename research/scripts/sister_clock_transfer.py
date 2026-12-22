"""Transfer observed mammary-cell division risk with or without the history of a cell's family."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import expit

from lfct_fields import physical_clock, xml_view
from lineage_clock import load, save
from rb_lineage_division import AGES, assess, coefficients, matrix
from rb_sister_transfer import FAMILY_KEYS, equal_field_weights, features_for_file

FIELDS = ("FLD_102","FLD_103","FLD_104","FLD_107","FLD_110","FLD_111","FLD_113")
CORE = ("constant","age","age_sister","age_family")


def graph_landmarks(field, view, width, height, first_frame, window_end):
    frame = {spot:t for t,spot,_,_ in view["spots"]}
    distance = {spot:min(x,y,width-x,height-y) for t,spot,x,y in view["spots"]}
    children, incoming = defaultdict(list),Counter()
    for a,b in view["edges"]:
        if frame[b] == frame[a]+1:
            children[a].append(b)
            incoming[b] += 1
    # A tracking gap starts a new cell of unknown age. Only carry identity
    # through a unique adjacent link, or assign two new identities at a split.
    cell_for = {}
    observed, mother, sibling, split, start = defaultdict(dict), {}, {}, {}, {}
    for t,spot,_,_ in view["spots"]:
        cell = cell_for.get(spot,spot)
        observed[cell][t] = distance[spot]
        kids = children[spot]
        if len(kids) in (1,2) and all(incoming[k]==1 for k in kids):
            if len(kids)==1:
                cell_for[kids[0]] = cell
            else:
                a,b=kids
                split[cell]=t+1
                mother[a]=mother[b]=cell
                sibling[a],sibling[b]=b,a
                start[a]=start[b]=t+1
    rows=[]
    for cell, birth in sorted(start.items()):
        m=mother[cell]
        for age in AGES:
            now=birth+4*age
            if now<first_frame or now+24>window_end or now not in observed[cell]:
                continue
            elapsed=(now-split.get(sibling[cell],np.inf))/4
            event=now<split.get(cell,np.inf)<=now+24
            rows.append({"field":field,"arm":"full_medium","id":f"{field}/{cell}","hour":now/4,"age":age,
                         "split":event,"resolved":event or now+24 in observed[cell],"distance":observed[cell][now],
                         "mother_known":int(m in start),"mother_lifetime_scaled":((birth-start[m])/4-20)/12 if m in start else 0.,
                         "sister_divided":int(elapsed>=0),"sister_recency":float(np.exp(-elapsed/6)) if elapsed>=0 else 0.})
    return rows


def design(rows,name):
    base=matrix(rows,"constant" if name=="constant" else "age",None)
    keys = FAMILY_KEYS if "family" in name else FAMILY_KEYS[2:] if name=="age_sister" else ()
    columns=[base,*([r[k] for r in rows] for k in keys)]
    if "boundary" in name:
        columns.append([np.clip(r["distance"]/20,0,3) for r in rows])
    return np.column_stack(columns)


def fit(rows,local):
    y=np.array([r["split"] for r in rows],dtype=float)
    weights=equal_field_weights(rows)
    names=(*CORE,"age_boundary","age_family_boundary") if local else CORE
    return {"parameters":{m:coefficients(design(rows,m),y,weights,False) for m in names},
            "donors":[{k:r[k] for k in ("age","field","split",*FAMILY_KEYS)} for r in rows]}


def probabilities(rows,trained):
    curves={m:expit(design(rows,m)@beta) for m,beta in trained["parameters"].items()}
    donors=trained["donors"]
    weight=equal_field_weights(donors)
    label=np.array([r["split"] for r in donors])
    base=np.average(label,weights=weight)
    for name,keys,scales in (("empirical_age",("age",),(3,)),
                             ("empirical_age_sister",("age","sister_divided"),(3,.35)),
                             ("empirical_family",("age",*FAMILY_KEYS),(3,.7,.7,.35,.5))):
        x=np.array([[d[k] for k in keys] for d in donors])
        prob=[]
        for row in rows:
            delta=(x-[row[k] for k in keys])/scales
            kernel=np.exp(-.5*(delta**2).sum(axis=1))*weight
            prob.append((kernel@label+2*base)/(kernel.sum()+2))
        curves[name]=np.array(prob)
    return curves


def field_view(raw, field, metadata, last):
    path=raw/f"MCF10A__20__Annotation__{field}.xml.gz"
    meta=metadata[field]
    if physical_clock(meta)!=15 or meta["magnification"]!=20:
        raise ValueError("Unverified Clemson clock")
    view=xml_view(path,15,last/4)
    width,height=meta["width_um"],meta["height_um"]
    for s in view["spots"]:
        s[2]*=width/view["width"]
        s[3]*=height/view["height"]
    return view,width,height


def freeze(csv_folder,raw,results):
    # Measured RB is unnecessary here; reuse the lineage features without
    # assigning an unmeasured growth-factor response to the independent lab.
    zero={"hours":[0],"EGF":[0.],"HGF":[0.],"OSM":[0.]}
    csvs=sorted(p for arm in ("EGF","HGF","OSM") for p in csv_folder.glob(arm+"_*.csv"))
    if len(csvs)!=14:
        raise ValueError("Expected 14 mitogen-treated CSVs")
    donor=[r for p in csvs for r in features_for_file(p,zero)]
    meta=load(results/"lfct_healthy_acquisition_clocks.json.gz")
    early={f:graph_landmarks(f,*field_view(raw,f,meta,192),0,192) for f in FIELDS}
    local={f:fit([r for name,group in early.items() if name!=f for r in group],True) for f in FIELDS}
    sources=[*csvs,results/"lfct_healthy_acquisition_clocks.json.gz",*(raw/f"MCF10A__20__Annotation__{f}.xml.gz" for f in FIELDS)]
    return {"external":fit(donor,False),"external_landmarks":len(donor),"local":local,
            "prefix_landmarks":{k:len(v) for k,v in early.items()},
            "source_sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in sources}}


def evaluate(raw,results,frozen,expected):
    if sha256(frozen.read_bytes()).hexdigest()!=expected:
        raise ValueError("Cross-lab fit has changed")
    locked=load(frozen)
    geometry=results/"lfct_healthy_acquisition_clocks.json.gz"
    if sha256(geometry.read_bytes()).hexdigest()!=locked["source_sha256"].get(geometry.name):
        raise ValueError("Acquisition geometry or clock changed after fitting")
    meta=load(geometry)
    rows,all_p=[],defaultdict(list)
    checks=0
    for field in FIELDS:
        path=raw/f"MCF10A__20__Annotation__{field}.xml.gz"
        if sha256(path.read_bytes()).hexdigest()!=locked["source_sha256"][path.name]:
            raise ValueError("Source changed after fitting")
        view,w,h=field_view(raw,field,meta,384)
        field_rows=graph_landmarks(field,view,w,h,192,384)
        for cut in (264,336):
            trimmed={**view,"spots":[s for s in view["spots"] if s[0]<=cut]}
            ids={s[1] for s in trimmed["spots"]}
            trimmed["edges"]=[(a,b) for a,b in view["edges"] if a in ids and b in ids]
            def prior(rr):
                return {(r["id"],r["hour"]):[r[k] for k in ("distance",*FAMILY_KEYS)] for r in rr if r["hour"]<=cut/4}
            prefix=prior(graph_landmarks(field,trimmed,w,h,192,384))
            if prefix!=prior(field_rows):
                raise ValueError("Lineage features change after truncating the future")
            checks+=len(prefix)
        for label,trained in (("external",locked["external"]),("local",locked["local"][field])):
            for key,v in probabilities(field_rows,trained).items():
                all_p[label+"_"+key].extend(v.tolist())
        rows+=field_rows
    return {"fit_sha256":expected,"rows":rows,"predictions":all_p,"prefix_checks":checks,
            "metrics":assess(rows,{k:np.array(v) for k,v in all_p.items()})}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    for mode,names in (("freeze",("csvs","raw","results","output")),("score",("raw","results","fit","output"))):
        sp=sub.add_parser(mode)
        for n in names:
            sp.add_argument(n,type=Path)
        if mode=="score":
            sp.add_argument("--sha256",required=True)
    a=p.parse_args()
    payload=freeze(a.csvs,a.raw,a.results) if a.mode=="freeze" else evaluate(a.raw,a.results,a.fit,a.sha256)
    save(a.output,payload)

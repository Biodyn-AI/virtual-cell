"""Study 702. Platform-only map builder and pure, single-array measurement functions."""
import argparse
from collections import defaultdict
import csv
from io import BytesIO,TextIOWrapper
import json
from pathlib import Path
import re
import sqlite3
import struct

import numpy as np

from scripts import systems_egf_reference as annotation
from scripts.systems_polysomes_reference import annotation as agilent_map


PLAN="bfc51b395f1c32470cd3216951492106b87bde115f447e7ea497b086f74c6908"
INPUTS={
    "genes.txt":"8366780952397e70092aed9919235914ac19b8d8f121587ce3db7d3d239989d2",
    "hgnc_complete_set.txt":"40c6b8be5076a51627fad2ce94a7d3b454d02eeae29a235548b1d73834bca4ea",
    "GPL6480.txt":"a3d870bec1e6805739db1b6001b500965714023c00915c7cc33e0dd07f319581",
    "GPL6244.annot.gz":"99ee70f87e02c75ff1c8dc57b6c40c0482c7ef2760e004301315ac34344ac6dc",
    "design.sqlite":"3815e9481688975b8f62e00356081a68bd8f6abe69596997d576757cee2523d6",
    "GSE18592.json":"985cb6291d82eb09a9bdb5e8ee5be41e48aa216368b6ea58347c1e46ea5f2c2a",
    "GSE22012.json":"cee8f87e3112231f87dbcb124e10ba4b17e1aa3684935d98f9443ca7cb81f2ff"
}
SITES={"Trento":"GSE22012","Brown":"GSE18592"}


def require(ok,detail):
    if not ok:
        raise ValueError(detail)


def assignments(site):
    """Replicate numbers exclude potential links across treatment AND fraction."""
    if site=="Trento":
        ids = {"reference":([547196,547197,547198,547199],[547200,547201,547202,547203]),
               "E2":([547161,547162,547163,547176],[547177,547178,547179,547180])}
    elif site=="Brown":
        ids = {"reference":([462338,462339,462340],[462341,462342,462343]),
               "E2":([462332,462333,462334],[462335,462336,462337])}
    else:
        raise ValueError("Unknown acquisition")
    rotations = []
    for i in range(len(ids["reference"][0])):
        row=dict(index=i+1,features={},controls={},exposed={},withheld={})
        for arm,k in (("total",0),("poly",1)):
            for cut,use,condition in (("features","controls","reference"),("withheld","exposed","E2")):
                runs=["GSM"+str(j) for j in ids[condition][k]]
                row[cut][arm]=runs.pop(i)
                row[use][arm]=tuple(runs)
        rotations.append(row)
    return rotations


def coordinates(db,clusters,size=1050):
    """Return zero-based row-major CEL indices, excluding repeated physical features."""
    invalid=db.execute("select count(*) from pmfeature where x<0 or y<0 or x>=? or y>=? "
                       "or fid<>1+x+y*? or x is null or y is null or fid is null",
                       (size,size,size)).fetchone()[0]
    require(invalid==0,"Physical coordinate conflict")
    # Count duplicates before excluding cross-hybridizing or non-main probes.
    sql="""
      with unique_fid as (
        select fid,min(fsetid) as fsetid from pmfeature group by fid having count(*)=1
      )
      select u.fid-1, m.meta_fsetid from unique_fid u
      join featureSet f using(fsetid) join core_mps m using(fsetid)
      where m.transcript_cluster_id=f.transcript_cluster_id and m.meta_fsetid=f.transcript_cluster_id
            and f.type=1 and f.crosshyb_type=1
    """
    loc=np.full(size*size,-1,dtype=np.int32)
    for position,cluster in db.execute(sql):
        if str(cluster) in clusters:
            require(loc[position]<0,"Repeated membership")
            loc[position]=clusters[str(cluster)]
    idx=np.flatnonzero(loc>=0)
    return idx,loc[idx]


def identity_maps(technical,genes):
    """Freeze HGNC identities and disallow conflicting previous symbols."""
    with (technical/"hgnc_complete_set.txt").open() as master:
        rows=[r for r in csv.DictReader(master,delimiter="\t") if r["status"]=="Approved"]
    coding=sorted(r["symbol"] for r in rows if r["locus_group"]=="protein-coding gene")
    require(coding==genes.tolist(),"HGNC order mismatch")
    with (technical/"GPL6480.txt").open(encoding="latin1") as source:
        mapping=agilent_map(source,rows,genes)
        source.seek(0)
        for line in source:
            if line.startswith("!platform_table_begin"):
                break
        allowed={r["ID"] for r in csv.DictReader(source,delimiter="\t",quoting=csv.QUOTE_NONE)
                 if r.get("CONTROL_TYPE")=="FALSE"}
    probes=np.array(sorted(allowed & mapping.keys()))
    agilent=probes,np.array([mapping[p] for p in probes])

    symbols,entrez,_=annotation.identities(rows)
    current={r["symbol"] for r in rows}
    for r in rows:
        for old in r["alias_symbol"].split("|"):
            if old not in current and symbols.get(old)!=r["symbol"]:
                symbols.pop(old,None)
    assigned=annotation.annotate(technical/"GPL6244.annot.gz",symbols,entrez,False)
    axis={gene:k for k,gene in enumerate(genes)}
    clusters={k:axis[g] for k,g in assigned.items() if g in axis}
    with sqlite3.connect((technical/"design.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        db.execute("pragma temp_store=memory")
        brown=coordinates(db,clusters)
    return {"Trento":agilent,"Brown":brown}


def build(root):
    root=root.resolve()
    tech=root/"technical"
    require(annotation.sha(root/"plan.md")==PLAN,"Technical scope mismatch")
    require(all(annotation.sha(tech/k)==pin for k,pin in INPUTS.items()),"Technical parent mismatch")
    genes=np.array((tech/"genes.txt").read_text().splitlines())
    output=root/"issued"
    output.mkdir()
    details={}
    for site,(probe,owner) in identity_maps(tech,genes).items():
        roster=json.loads((tech/(SITES[site]+".json")).read_text())["roster"]
        roles=assignments(site)
        for r in roster:
            role="features" if r["condition"]=="reference" else "withheld"
            require(roles[r["replicate"]-1][role][r["arm"]]==r["gsm"],"Run conflict")
        require(len(roster)==4*len(roles),"Incomplete series")
        count=np.bincount(owner,minlength=len(genes))
        require(len(probe)==len(np.unique(probe))==count.sum()>0,"Invalid probe design")
        dest=output/(site+".npz")
        with dest.open("xb") as f:
            np.savez_compressed(f,probe=probe,owner=owner,count=count,genes=genes)
        details[site]=dict(sha256=annotation.sha(dest),assignments=roles,
                           mapped=int(np.sum(count>0)),probes=len(probe))
    with (output/"issued.json").open("x") as f:
        json.dump(dict(plan=PLAN,inputs=INPUTS,sites=details,code=annotation.sha(Path(__file__))),
                  f,sort_keys=True,indent=2)
        f.write("\n")


def load(root,site):
    output=Path(root)/"issued"
    receipt=json.loads((output/"issued.json").read_text())
    require(receipt["plan"]==PLAN and receipt["inputs"]==INPUTS and site in SITES,"Wrong study")
    file=output/(site+".npz")
    require(annotation.sha(file)==receipt["sites"][site]["sha256"],"Map changed")
    with np.load(file) as f:
        return dict(site=site,**dict(f))


class _Cursor:
    """Bounded scalar reads. Calvin uses network byte order, XDA uses little endian."""

    def __init__(self,payload,endian):
        self.payload,self.endian,self.pos=payload,endian,0

    def read(self,n):
        end=self.pos+n
        require(0<=n and end<=len(self.payload),"Truncated CEL")
        raw=self.payload[self.pos:end]
        self.pos=end
        return raw

    def uint(self):
        return struct.unpack(self.endian+"I",self.read(4))[0]

    def text(self):
        return self.read(2*self.uint()).decode("utf-16be").rstrip("\0")

    def blob(self):
        return self.read(self.uint())

    def params(self):
        fields={}
        for _ in range(self.uint()):
            key=self.text()
            fields[key]=self.blob()
            self.text()
        return fields


def cel(payload,size=1050):
    """Decode the sole intensity plane. Skip all other planes and scan metadata."""
    shape=(size,size,size*size)
    if payload[:4]==b"@\0\0\0":
        cur=_Cursor(payload,"<")
        require((cur.uint(),cur.uint())==(64,4),"Invalid XDA version")
        require(tuple(cur.uint() for _ in range(3))==shape,"Invalid XDA geometry")
        require(re.search(rb"(?i)\bHuGene-1_0-st-v1\b",cur.blob()),"Unexpected XDA array")
        cur.blob()
        cur.blob()
        cur.read(16)
        raw=cur.read(10*size*size)
        return np.frombuffer(raw,dtype="<f4,<f4,<i2")["f0"].astype(float)

    cur=_Cursor(payload,">")
    require(cur.read(2)==b";\x01" and cur.uint()==1,"Expected single-channel Calvin v1")
    group=cur.uint()
    require(cur.blob()==b"affymetrix-calvin-intensity","Wrong Calvin file type")
    cur.blob()
    cur.text()
    cur.text()
    meta=cur.params()
    chip=meta.get("affymetrix-array-type",b"").decode("utf-16be").rstrip("\0").strip()
    require(chip.lower()=="hugene-1_0-st-v1","Unexpected Calvin array")
    for suffix in ("rows","cols"):
        value=meta.get("affymetrix-cel-"+suffix,b"")
        require(int.from_bytes(value[:4],"big")==size,"Invalid Calvin geometry")
    require(group>=cur.pos,"Invalid group offset")
    cur.pos=group
    cur.uint()
    offset,count=cur.uint(),cur.uint()
    cur.text()
    require(0<count<=64,"Invalid Calvin data-set count")
    plane=None
    for _ in range(count):
        require(offset>=cur.pos,"Invalid data-set offset")
        cur.pos=offset
        start,offset,name=cur.uint(),cur.uint(),cur.text()
        if name!="Intensity":
            continue
        require(plane is None,"Ambiguous intensity plane")
        cur.params()
        require(cur.uint()==1 and cur.text()=="Intensity","Invalid intensity column")
        encoding=(cur.read(1)[0],cur.uint())
        dtype={(6,4):">f4",(3,2):">u2"}.get(encoding)
        require(dtype and cur.uint()==size*size and start>=cur.pos,"Invalid intensity shape")
        stop=start+size*size*encoding[1]
        require(stop<=len(payload),"Truncated intensity")
        plane=np.frombuffer(payload[start:stop],dtype=dtype).astype(float)
    require(plane is not None,"Missing intensity")
    return plane


def log_signal(signal):
    require(np.isfinite(signal).all() and (signal>=0).all(),"Invalid physical intensity")
    return np.log2(np.where(signal==0,.5,signal))


def agilent(payload,probes):
    by_probe=defaultdict(list)
    seen=set()
    used=set(probes)
    with TextIOWrapper(BytesIO(payload),encoding="latin1") as lines:
        for line in lines:
            if line.startswith("FEATURES\t"):
                header=line.rstrip().split("\t")
                break
        else:
            raise ValueError("No Agilent features")
        i,j,k,m=map(header.index,("FeatureNum","ProbeName","ControlType","gProcessedSignal"))
        for line in lines:
            if not line.startswith("DATA\t"):
                continue
            row=line.split("\t")
            if row[k]!="0":
                continue
            index=int(row[i])
            require(index not in seen,"Duplicate physical spot")
            seen.add(index)
            if row[j] in used:
                by_probe[row[j]].append(float(row[m]))
    require(set(by_probe)==used,"Missing mapped probes")
    values=[by_probe[p] for p in probes]
    counts=np.array([len(v) for v in values])
    logs=log_signal(np.concatenate(values))
    return np.add.reduceat(logs,np.cumsum(counts)-counts)/counts


def measure(design,payload):
    """Pure single-array response. Unmapped genes remain missing on the fixed coding axis."""
    if design["site"]=="Brown":
        logs=log_signal(cel(payload)[design["probe"]])
    else:
        require(design["site"]=="Trento","Unknown design")
        logs=agilent(payload,design["probe"])
    count=design["count"]

    def average(values):
        total=np.bincount(design["owner"],weights=values,minlength=len(count))
        return total/np.where(count>0,count,np.nan)

    level=average(logs)
    return dict(level=level-np.nanmedian(level),above=average(logs>np.quantile(logs,.2)),
                count=count,genes=design["genes"])


def _check(required,packets):
    require(set(required)==set(packets) and len(set(required))==len(required),"Wrong input roles")
    first=next(iter(packets.values()))
    for item in packets.values():
        for key in ["count","genes"]:
            require(np.array_equal(first[key],item[key]),"Mixed physical designs")
    return first


def feature_matrix(rotation,controls):
    run=rotation["features"]
    first=_check(run.values(),controls)
    t,p=(controls[run[a]] for a in ("total","poly"))
    count=first["count"]
    return np.column_stack((t["level"],p["level"],t["level"]-p["level"],t["above"],p["above"],
                            np.log2(np.where(count>0,count,np.nan))))


def response(rotation,scored):
    """Score side only. Never pass the complete contrast to a fitted predictor."""
    arms=("total","poly")
    first=_check([k for group in ("controls","exposed") for a in arms for k in rotation[group][a]],scored)

    def level(group,arm):
        return np.mean([scored[k]["level"] for k in rotation[group][arm]],axis=0)

    t,p=(level("exposed",a)-level("controls",a) for a in arms)
    return dict(genes=first["genes"],total=t,poly=p,y=p-t)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    build(parser.parse_args().folder)

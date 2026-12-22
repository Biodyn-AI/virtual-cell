"""Reconstruct count trajectories from the original McLean live-cell object table."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


TRACKS_SHA="96949905ca2435ce687bbae058a32509ad57a6768d9ab9eb8dad4142b4a27557"


def derive(tracks,reference):
    if hashlib.sha256(tracks.read_bytes()).hexdigest()!=TRACKS_SHA:
        raise ValueError("Unexpected original McLean object table")
    counts=defaultdict(lambda:[0]*49)
    owner={}
    total=0
    with ZipFile(tracks) as z, z.open("LigandCombination_LCimagingTracks.csv") as binary:
        rows=csv.reader(io.TextIOWrapper(binary,encoding="utf-8"))
        header=next(rows)
        fields=[header.index(x) for x in ("ImageNumber","Metadata_Field","Metadata_Plate","treatment")]
        for row in rows:
            image,site,plate,condition=[row[i] for i in fields]
            clock=int(image)-1
            if clock<0:raise ValueError("Invalid ImageNumber")
            if clock>=49:continue
            if owner.setdefault((plate,site),condition)!=condition:raise ValueError("Field treatment changed")
            counts[(condition,plate,site)][clock]+=1
            total+=1
    prior=json.loads(reference.read_text())["counts"]
    for condition,plates in prior.items():
        for plate,expected in plates.items():
            series=[v for (arm,p,_),v in counts.items() if (arm,p)==(condition,plate)]
            if len(series)!=expected["fields"] or not all(v[0]>0 for v in series):
                raise ValueError("Mismatch in site census")
            relative=[mean(v[j]/v[0] for v in series) for j in range(49)]
            if not all(isclose(a,b,abs_tol=1e-10) for a,b in zip(relative,expected["relative_by_field"])):
                raise ValueError("Original counts disagree with verified field-relative trajectories")
    records=[dict(treatment=arm,plate=p,well=s.split("_")[0],field=s,counts=c)
             for (arm,p,s),c in sorted(counts.items())]
    return dict(tracks_sha256=TRACKS_SHA,reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                objects=total,hours=[j/2 for j in range(49)],fields=records)


def write(path,document):
    path.write_bytes(gzip.compress(json.dumps(document,separators=(",",":"),sort_keys=True).encode(),mtime=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("tracks","reference","out"):p.add_argument(name,type=Path)
    a=p.parse_args()
    write(a.out,derive(a.tracks,a.reference))

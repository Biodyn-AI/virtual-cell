"""Reproduce the external dynamic and late steady-state isotope tests from authors' records."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from openpyxl import load_workbook
from PIL import Image

from external_rna_v2 import sha
from metabolic_lactate_isotope import isotope_fractions
from superiority_carbon_kinetics import bar_fractions, distribution, extrapolators


def spatial(folder, future):
    for condition, file_no in (("normoxia",6),("hypoxia",7)):
        book=load_workbook(folder/f"41467_2019_9352_MOESM{file_no}_ESM.xlsx", read_only=True,data_only=True)
        grid=list(book.active.values);book.close()
        for j,compartment in enumerate(("mitochondria","cytosol")):
            for compound in ("malate","citrate","aKG"):
                rows=[r for r in grid[2:] if r[0]==compound]
                if [r[1] for r in rows] != [f"m+{i}" for i in range(len(rows))]:
                    raise ValueError("Mass index mismatch")
                dates=[];curves=[]
                for col in range(2+18*j,20+18*j,2):
                    minute=int(grid[1][col].split()[0])
                    if (future and minute>180) or (not future and minute<=180):
                        val=isotope_fractions([[r[col] for r in rows]])[0]
                        if np.isfinite(val).all():
                            dates.append(minute/60); curves.append(val)
                yield "Lee/HeLa/"+condition+"/"+compartment+"/"+compound,dates,np.array(curves)


def digitized(folder, future, shift):
    for imgno,cell,tracer,times,stage_names in (
            (2,"HEK293T","glucose",(0,1,3,6,24),("WT","PDHA1_KO")),
            (0,"A549","glutamine",(0,.5,1,3,6),("control","doxycycline"))):
        image=np.array(Image.open(folder/f"hek293panel-{imgno:03}.png").convert("RGB"))
        if imgno==2:
            axes=[(58,149),(267,358)]
            compounds=(("pyruvate",4),("lactate",4),("citrate",7),("aKG",6),("fumarate",5),("malate",5))
            palette=image[[45,64,82,102,120,138,157],1304]
        else:
            axes=[(60,151),(279,370)]
            compounds=(("glutamine",6),("glutamate",6),("aKG",6),("fumarate",5),("malate",5),("aspartate",5))
            palette=image[[49,69,87,104,121,140,159],1304]
        for j,(compound,ions) in enumerate(compounds):
            top,bottom=axes[j//3]
            left=(257,681,1113)[j%3]
            mask=image[bottom-7].min(axis=1)<180
            runs=np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
            centers=[(a+b-1)//2 for a,b in runs if left<a<left+165 and 7<=b-a<=16]
            if len(centers)!=10:
                raise ValueError(f"{cell}/{compound} yielded {len(centers)} bars")
            for h,name in enumerate(stage_names):
                dates=[];curves=[]
                for i,t in enumerate(times):
                    if future == (i==len(times)-1):
                        dates.append(t);curves.append(bar_fractions(image,centers[5*h+i],top,bottom,palette[:ions],shift))
                yield f"DirectInfusion/{cell}/{tracer}/{name}/{compound}",dates,np.array(curves)


def stationary(folder, future):
    text=(folder/"2023_supplement.txt").read_text().split("Supplementary Table 14.")[-1]
    measured={}
    for line in text.splitlines():
        match=re.match(r"^\s*([A-Za-z0-9()/+_-]+)\s+(M\+\d+)\s+(.*)",line)
        if not match:
            continue
        name,ion,body=match.groups()
        # Glutamine's four entries are blank throughout the 6-phosphogluconate
        # block. Read the aligned physical columns so glucose cannot shift left.
        ends=np.asarray([59,78,98,115,136,153,176,193])
        values=np.full(8,np.nan)
        for token in re.finditer(r"\S+",body):
            right=match.start(3)+token.end()
            position=int(np.argmin(abs(ends-right)))
            if abs(ends[position]-right)>4 or np.isfinite(values[position]):
                raise ValueError("Unexpected table 14 column alignment")
            values[position]=float(token.group())
        for tracer,index in (("glutamine",0),("glucose",4)):
            key="CODE-MFA/HeLa/"+tracer+"/"+name
            mass=int(ion[2:]); vector=measured.setdefault(key,[])
            if mass!=len(vector):
                raise ValueError("Unsorted mass increments")
            vector.append(float(values[index+(2 if future else 0)]))
    for k,v in measured.items():
        v=isotope_fractions([v])[0]
        if np.isfinite(v).all():
            yield k,[48] if future else [24],v[None,:]


def observations(folder, future, shift):
    return [*spatial(folder,future),*digitized(folder,future,shift),*stationary(folder,future)]


def prepare(folder):
    source=folder/"source"
    inputs={}
    for shift in (-1,0,1):
        inputs[str(shift)]={k:dict(hours=t,values=v.tolist()) for k,t,v in observations(source,False,shift)}
    (folder/"series_inputs.json").write_text(json.dumps(inputs,indent=2)+"\n")


def freeze(folder):
    path=folder/"series_inputs.json"
    old=json.loads(path.read_text())
    output={}
    for shift,panels in old.items():
        series={}
        for key,d in panels.items():
            t=np.array(d["hours"]);y=np.array(d["values"])
            if key.startswith("CODE-MFA"):
                # Only one earlier measurement is available. Preserve the observed
                # labeled composition when extrapolating its total enrichment.
                enrichment=1-y[-1,0]; shape=y[-1,1:]/max(enrichment,1e-12)
                extra=1-(1-enrichment)**2
                p=distribution(np.r_[1-extra,extra*shape])
                pred={"24_to_48":dict(persistence=y[-1].tolist(), one_stage=p.tolist(),
                                       weak_turnover=(.1*p+.9*y[-1]).tolist())}
            else:
                horizons=(12,24) if key.startswith("Lee/") else (24 if "HEK293T/" in key else 6,)
                pred={str(h):{k:v.tolist() for k,v in extrapolators(t,y,h).items()} for h in horizons}
            series[key]=pred
        output[shift]=series
    dest=folder/"series_forecasts.json"
    dest.write_text(json.dumps(output,separators=(",",":"),allow_nan=False)+"\n")
    (folder/"series_seal.json").write_text(json.dumps(dict(input_sha256=sha(path),forecast_sha256=sha(dest)),indent=2)+"\n")


def score(folder):
    path=folder/"series_forecasts.json"
    receipt=json.loads((folder/"series_seal.json").read_text())
    if sha(path)!=receipt["forecast_sha256"]:
        raise ValueError("Sealed forecasts changed")
    predictions=json.loads(path.read_text())
    summary={}; rows=[]
    for shift,panels in predictions.items():
        groups={}
        for key,times,truth in observations(folder/"source",True,int(shift)):
            if key not in panels:
                continue
            for t,y in zip(times,truth):
                horizon="24_to_48" if key.startswith("CODE-MFA") else str(int(t))
                source=key.split("/")
                arm=(f"{source[0]}/{source[1]}/{horizon}")
                estimates=panels[key][horizon]
                loss={k:float(.5*abs(np.asarray(v)-y).sum()) for k,v in estimates.items()}
                if shift=="0":
                    rows.append(dict(id=key,horizon=horizon,observed=y.tolist(),errors=loss))
                groups.setdefault(arm,[]).append(loss)
        summary[shift]={k:dict(profiles=len(values),means={m:float(np.mean([v[m] for v in values]))
                           for m in values[0]}) for k,values in groups.items()}
    (folder/"series_evaluation.json").write_text(json.dumps(rows,indent=2)+"\n")
    (folder/"series_scores.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","freeze","score"));p.add_argument("folder",type=Path)
    args=p.parse_args()
    {"prepare":prepare,"freeze":freeze,"score":score}[args.stage](args.folder)

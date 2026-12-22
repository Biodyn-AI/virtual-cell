"""Independently test finite nutrient exchange forecasts in two additional breast cell lines."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

from exchange_growth_capacity import lactate_yield, substrate
from forecast_metabolic_multitask import forecast_medium
from score_exchange_reference_transfer import save

PAGES = {"MCF7": (3,"fafc39a0ee617230f37f66e8a0505bbebc41c3a6187b096d5c4d27f5ca1673b1"),
         "MDA-MB-231": (4,"0f3c7dbbd2a4bbfa621abf5cae047cccf144cef0d240f208190d4ab2e3cbcf55")}
MARKERS = {"MCF7": (1445.,800.,1169.5,1039.,1050.5),
           "MDA-MB-231": (2224.5,1581.5,1972.5,1802.5,1810.)}


def source_levels(text,cell,hour):
    if cell not in text or "Measured extracellular metabolite concentrations" not in text or hour not in (24,48):
        raise ValueError("Unexpected table or clock")
    records = {"control":{}, "high_lactate":{}}
    for line in text.splitlines():
        match = re.match(r"^\s*(Glucose|Glutamine|Lactate) \(N=\d+\)\s+(.*)$",line)
        if match:
            fields = match[2].split()
            if len(fields)!=8:
                raise ValueError("Each medium must supply concentration and SD at both clocks")
            for c,i in (("control",0),("high_lactate",4)):
                records[c][match[1].lower()] = float(fields[i+(0 if hour==24 else 2)])
    if any(len(v)!=3 for v in records.values()):
        raise ValueError("Missing medium concentration")
    return records


def forecast(cell,condition,early,delta_pixels=0):
    low,high,at0,at24,high24 = MARKERS[cell]
    day1 = at24 if condition=="control" else high24
    rate = (at0-day1+delta_pixels)*math.log(8)/(24*(low-high))
    nominal = {"glucose":5.,"glutamine":3.,"lactate":0. if condition=="control" else 20.}
    all_curves = forecast_medium(nominal,early,rate,24,48)
    finite = {m:substrate([0,24],[nominal[m],early[m]],48,rate,1. if m=="glucose" else float("inf"))
              for m in nominal}
    ratio = lactate_yield([nominal["glucose"],early["glucose"]],[nominal["lactate"],early["lactate"]])
    for name, curved in (("coupled_zero_K",all_curves["integrated_biomass"]),("coupled_finite",finite)):
        pred = dict(curved)
        if ratio is not None:
            pred["lactate"] = max(0.,early["lactate"]+ratio*(early["glucose"]-pred["glucose"]))
        all_curves[name] = pred
    all_curves["finite_substrate"] = finite
    return {"growth_per_h":rate,"early":early,"predictions":all_curves}


def read(directory,cell,hour):
    page,expected = PAGES[cell]
    source = directory/f"breast-page-{page}.txt"
    if hashlib.sha256(source.read_bytes()).hexdigest()!=expected:
        raise ValueError("Changed text export of source table")
    return source_levels(source.read_text(),cell,hour)


def evaluate(rows, directory):
    observed={c:read(directory,c,48) for c in PAGES}
    scores={}
    for displacement,r in rows.items():
        arms={}
        for cell,media in r.items():
            for condition,curves in media.items():
                arms[cell+"_"+condition]={method: {m:abs(v-observed[cell][condition][m]) for m,v in p.items()}
                                           for method,p in curves["predictions"].items()}
        methods=next(iter(arms.values()))
        scores[displacement]={"absolute_errors":arms,"mae_mM":{m:mean(mean(v[m].values()) for v in arms.values()) for m in methods}}
    return {"scores":scores,"observed_mM":observed}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","score"))
    parser.add_argument("directory",type=Path)
    parser.add_argument("--results",type=Path,default=Path(__file__).resolve().parents[1]/"results")
    args=parser.parse_args()
    path=args.results/"exchange_breast_frozen.json.gz"
    if args.mode=="freeze":
        out={shift:{cell:{c:forecast(cell,c,e,shift) for c,e in read(args.directory,cell,24).items()}
                    for cell in PAGES} for shift in (0,2,-2)}
        save(path,{"forecasts":out,"page_sha256":{c:v[1] for c,v in PAGES.items()},"markers":MARKERS})
    else:
        r=evaluate(json.loads(gzip.decompress(path.read_bytes()))["forecasts"],args.directory)
        r["frozen_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
        save(args.results/"exchange_breast_external_scores.json.gz",r)

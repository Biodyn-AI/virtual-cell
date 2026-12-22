"""Calibrate a late epithelial–mesenchymal state correction using two donor studies."""
import argparse
import csv
import gzip
from pathlib import Path
from statistics import mean, median
import numpy as np
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_cross_lab import boston
from score_tgfb_six_day_native import FORECAST as NATIVE
from score_tgfb_sustained_rna import HGNC, sequenced
from score_tgfb_transcription_occupancy import SOURCES

MARKERS = {"CDH1":-1,"EPCAM":-1,"CDH2":1,"FN1":1}
OUT = RESULTS/"lyon_emt_state_forecast.json.gz"
DONOR = RESULTS/"tgfb_sustained_rna_forecasts.json.gz"


def emt_coordinate(changes):
    require(MARKERS.keys() <= changes.keys(), "Missing epithelial or mesenchymal marker")
    return max(0.,median(sign*changes[g] for g,sign in MARKERS.items()))


def shared_slope(states,residuals):
    require(len(states) == len(residuals) == 2, "Expected both independent donors")
    slopes = []
    for x,y in zip(states,residuals):
        require(len(x) == len(y) == 3 and np.isfinite([x,y]).all() and x@x > 0, "Unidentified donor slope")
        slopes.append(float(x@y/(x@x)))
    return min(slopes,key=abs) if slopes[0]*slopes[1] > 0 else 0.


def marker_ids(hgnc):
    require(sha(hgnc) == HGNC, "Changed approved gene mapping")
    with hgnc.open() as f:
        registered = {r["symbol"]:r["ensembl_gene_id"] for r in csv.DictReader(f,delimiter="\t")
                      if r["status"] == "Approved" and r["symbol"] in MARKERS}
    require(registered.keys() == MARKERS.keys() and len(set(registered.values())) == 4,"Ambiguous EMT markers")
    return registered


def fpkm_marker_changes(directory,day):
    name,expected = SOURCES["GSE122093"]
    source = directory/name
    require(sha(source) == expected,"Changed donor marker library")
    with gzip.open(source,"rt") as f:
        rows = csv.DictReader(f,delimiter="\t")
        marker_rows = [r for r in rows if r["Gene"] in MARKERS]
    require(len(marker_rows) == 4 and {r["Gene"] for r in marker_rows} == MARKERS.keys(),"Repeated or missing marker")
    observed = {}
    for r in marker_rows:
        untreated = np.array([float(r[f"control_{i}"]) for i in (1,2,3)])
        treated = np.array([float(r[f"{day}D_{i}"]) for i in (1,2,3)])
        require(np.isfinite([untreated,treated]).all() and untreated.min() > 0 and treated.min() >= 0,"Invalid marker abundance")
        observed[r["Gene"]] = np.log2((treated+.1)/(untreated+.1)).mean()
    return observed


def forecast(directory,hgnc):
    require(sha(NATIVE) == "926e0055d3b9a9fbd1fd63c5ecacbecee98f638b89a9ed00e1bc5b29e108c18a","Wrong native prediction")
    registered = read_json(DONOR)["ids"]
    markers = marker_ids(hgnc)
    require(set(markers).isdisjoint(registered),"Marker leaks a prediction target")
    ids = {**registered,**markers}
    frozen = read_json(NATIVE)
    days = [2,3,5]
    clocks = tuple((d*1440,f"TGF_day_{d}") for d in days)
    bos,source = boston(directory,hgnc,{g:{"id":v} for g,v in ids.items()},clocks,HGNC)
    batches = {"Boston":[{g:mean(v[minute]) for g,v in bos.items()} for minute,_ in clocks], "GSE122093":[]}
    sources = {"Boston":source,"GSE122093":{}}
    for d in days:
        obs,receipt = sequenced(directory,"GSE122093",d*24,ids)
        batches["GSE122093"].append({**{g:mean(v[d*1440]) for g,v in obs.items()}, **fpkm_marker_changes(directory,d)})
        sources["GSE122093"][d] = receipt
    states = {s:np.array([emt_coordinate(v) for v in points]) for s,points in batches.items()}
    slopes = {}
    native = frozen["models"]["native_weighted"]
    ix = [frozen["minutes"].index(d*1440) for d in days]
    eligible = sorted(set(registered).intersection(*(v.keys() for a in batches.values() for v in a)))
    for g in registered:
        residuals = [np.array([point[g]-native[g][i] for point,i in zip(points,ix)]) for points in batches.values()] if g in eligible else []
        slopes[g] = shared_slope(list(states.values()),residuals) if residuals else 0.
    evaluated = np.arange(1,6)
    clock_state = np.interp(evaluated,[0,*days],[0.,*np.mean(list(states.values()),axis=0)])
    clock_predictions = {g:[native[g][frozen["minutes"].index(int(d)*1440)]+slopes[g]*st for d,st in zip(evaluated,clock_state)]
                         for g in registered}
    return dict(marker_ids=markers,target_ids=registered,donor_marker_log2={s:[{g:v[g] for g in markers} for v in points] for s,points in batches.items()},
                donor_state={s:x.tolist() for s,x in states.items()},donor_days=days,eligible=eligible,slopes=slopes,
                maximum_state=max(x.max() for x in states.values()),clock_state=clock_state.tolist(),clock_predictions=clock_predictions,
                historical=read_json(DONOR)["historical"],native_sha256=sha(NATIVE),source_receipts=sources,
                plan_sha256=sha(RESULTS.parent/"docs/LYON_EMT_STATE_TRANSFER_PLAN.md"),runner_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("directory",type=Path)
    cmd.add_argument("hgnc",type=Path)
    args = cmd.parse_args()
    save(OUT,forecast(args.directory,args.hgnc))
    print(sha(OUT))

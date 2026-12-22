"""Predict RNA after a human cell leaves quiescence, from a donor synthesis and decay model."""
import argparse
import csv
import gzip
import hashlib
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np

from phase_clock_transfer import write_json

GRID = np.linspace(0., 24., 97)
FAN_HOURS = (0,3,6,9,12,15,24)
SENTINELS = ("MKI67","PCNA","MCM2","MCM3","MCM4","MCM5","MCM6","MCM7","CCNA2","CCNB1","CDK1","CDC20")


def read_json(path):
    payload = path.read_bytes()
    return json.loads(gzip.decompress(payload) if path.suffix == ".gz" else payload)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relax(drivers, step, half, initial):
    """Integrate d(stock)/dt = k (input - stock) with a midpoint input per interval."""
    decay = 2.**(-step / np.asarray(half))
    history = np.empty_like(drivers, dtype=float)
    history[0] = initial
    for i in range(1,len(history)):
        history[i] = decay*history[i-1] + (1-decay)*(drivers[i]+drivers[i-1])/2
    return history


def synthesis(x, y, ridge):
    """Solve three bounded birth coefficients per gene; one active-set solve serves every gene."""
    width = x.shape[1]
    X = np.vstack([x,np.sqrt(ridge)*np.eye(width)])
    Y = np.vstack([y,np.full((width,y.shape[1]),np.sqrt(ridge))])
    best = np.zeros((width,y.shape[1]))
    loss = np.sum(Y**2,axis=0)
    for size in range(1,width+1):
        for selected in combinations(range(width),size):
            design = X[:,selected]
            weights = np.linalg.lstsq(design,Y,rcond=None)[0]
            error = ((design@weights-Y)**2).sum(axis=0)
            take = (weights >= 0).all(axis=0) & (error < loss)
            best[:,take] = 0.
            best[np.ix_(selected, np.flatnonzero(take))] = weights[:,take]
            loss[take] = error[take]
    return best


def basis(clock, commitment, half):
    pulse = np.exp(-clock/2.)
    fractions = np.column_stack([pulse*(1-commitment), (1-pulse)*(1-commitment), commitment])
    live = relax(fractions,clock[1]-clock[0],half,0.)
    return live, 2.**(-clock/half)


def interpolate(grid, curves, clocks):
    # The compact indexing below is valid on a regular, zero-origin grid.
    if len(grid) < 2 or grid[0] != 0 or not np.allclose(np.diff(grid), grid[1]-grid[0]) or grid[1] <= 0:
        raise ValueError("Donor curves require a regular time grid starting at zero")
    frame = np.asarray(clocks)*(len(grid)-1)/(grid[-1]-grid[0])
    lo = np.floor(frame).astype(int).clip(0,len(grid)-1)
    hi = (lo+1).clip(0,len(grid)-1)
    alpha = (frame-lo).clip(0.,1.)
    return curves[:,lo]*(1-alpha) + curves[:,hi]*alpha


def calibrate_prefix(grid, donor, hours, values):
    use = np.asarray(hours) <= 8.
    hx = np.asarray(hours)[use]
    observed = values[:,use]
    reference = interpolate(grid,donor,hx)
    # The final available sample anchors absolute expression. Its residual
    # contributes to future predictions only in the matched-information tier.
    last = observed[:,-1,None]
    centered = donor - reference[:,-1,None]
    gain = (np.sum(reference*observed,axis=1)+.5)/(np.sum(reference**2,axis=1)+.5)
    gain = np.clip(gain,0.,3.)
    # Select one study-wide speed and amplitude across all available genes at
    # the early visits. Saturate the donor trajectory at its last observed time.
    best = (np.inf,1.,1.)
    for speed in (.65,.8,1.,1.2,1.5):
        x = interpolate(grid,donor,np.minimum(grid[-1],hx*speed))
        amp = float(np.clip((np.sum(x*observed)+1.)/(np.sum(x*x)+1.),.1,2.))
        error = np.mean(np.abs(observed-amp*x))
        if error < best[0]:
            best = (error,speed,amp)
    _, speed, amp = best
    retimed = interpolate(grid,donor,np.minimum(grid[-1],grid*speed))
    return {"anchored":last+centered,"gain":last+centered*gain[:,None],
            "shared_clock":last+amp*(retimed-interpolate(grid,retimed,hx[-1:]))}


def training(raw, results):
    audit = read_json(results/"ccne2_medium_release_external_score.json.gz")
    count_file = raw/"fan-counts.gz"
    if digest(count_file) != audit["matrix_sha256"]:
        raise ValueError("Unexpected donor count matrix")
    normalized = audit["factors"]["median_ratio"]
    donor, consistent, seen, ambiguous = {}, {}, set(), set()
    with gzip.open(count_file,"rt") as stream:
        rows = csv.reader(stream,delimiter="\t")
        header = next(rows)[2:]
        if header != audit["sample_columns"]:
            raise ValueError("Donor RNA/library manifest mismatch")
        batches = {t:[i for i,col in enumerate(header) if re.fullmatch(
            rf"replicate[123]-{t}h"+(" DMSO" if t else ""),col)] for t in FAN_HOURS}
        if [len(x) for x in batches.values()] != [3,3,3,3,3,3,2]:
            raise ValueError("Missing untreated or vehicle donor measurements")
        used = [i for indices in batches.values() for i in indices]
        for row in rows:
            gene = row[0]
            if gene in seen:
                # The published table includes duplicated/spreadsheet-converted labels.
                # Discard every row bearing an ambiguous label, regardless of counts.
                ambiguous.add(gene)
                continue
            seen.add(gene)
            counts = np.asarray(row[2:],dtype=int)
            if np.min(counts[used]) < 10 or gene in ("PTGS2","ACTN1"):
                continue
            vals = counts/normalized
            means = [vals[ix].mean() for ix in batches.values()]
            donor[gene] = np.log2(np.asarray(means)/means[0])
            base = {header[i].split("-")[0]:vals[i] for i in batches[0]}
            signs = [np.sign(vals[i] - base[header[i].split("-")[0]]) for i in batches[24]]
            consistent[gene] = float(abs(sum(signs)) == len(signs))
    genes=sorted(set(donor)-ambiguous)
    curves=np.array([donor[g] for g in genes])
    measured=read_json(results/"rb_phase_refeed_validation.json")["observations"]["markers"]
    native=read_json(results/"rb_phase_refeed_frozen.json.gz")
    tx, vx=zip(*sorted((float(k),float(v)) for k,v in measured.items()))
    f=np.interp(GRID,[0,*tx,24],np.maximum.accumulate([2.22,*vx,84.58]))
    real=np.clip((f-f[0])/(f[-1]-f[0]),0,1)
    v=np.interp(GRID,native["hours"],native["predicted"]["conventional_20ng/Min"])
    native_fraction=np.clip((v-v[0])/(v[-1]-v[0]),0,1)
    ref={}
    for tag,c,half in (("entry",real,4.),("entry_2h",real,2.),("entry_8h",real,8.),
                       ("native_entry",native_fraction,4.),("linear_entry",GRID/24.,4.)):
        x, init=basis(GRID,c,half)
        indices=np.array(FAN_HOURS)*4
        coef=synthesis(x[indices],2.**curves.T-init[indices,None],.10)
        ref[tag]={"weights":coef.T.round(7).tolist(),"basis":x.tolist(),"initial":init.tolist()}
    path=results/"ccne2_medium_release_native.json.gz"
    native_rna=read_json(path)["concentration_nM"]["48"]["1.0"]
    native_symbol = {audit["target_identities"].get(g,[None,g])[1]:np.log2(np.array(v)/v[0]).tolist()
                     for g,v in native_rna.items() if min(v)>0}
    return {"excluded_nonunique_donor_labels":sorted(ambiguous), "genes":genes,"donor_log2":curves.round(7).tolist(),"grid":GRID.tolist(),"fits":ref,
            "consistent":[consistent[g] for g in genes],"native_rna_log2":native_symbol,
            "inputs":{p.name:digest(p) for p in (count_file,path,results/"rb_phase_refeed_frozen.json.gz",
                    results/"rb_phase_refeed_validation.json",results/"ccne2_medium_release_external_score.json.gz")}}


def methods(model, ids):
    raw=np.asarray(model["donor_log2"])[ids]
    empirical=np.stack([np.interp(GRID,FAN_HOURS,row) for row in raw])
    last=raw[:,-1,None]
    linear=raw@np.array(FAN_HOURS)/sum(np.array(FAN_HOURS)**2)
    curves={"constant":np.zeros_like(empirical),"donor":empirical,"half_donor":.5*empirical,
            "donor_24h":np.broadcast_to(last,empirical.shape),
            "linear":linear[:,None]*GRID,
            "sign_consistent":empirical*np.asarray(model["consistent"])[ids,None]}
    for tag,fit in model["fits"].items():
        co=np.asarray(fit["weights"])[ids]
        curves[tag]=np.log2(np.maximum(1.e-10,np.asarray(fit["initial"])+co@np.asarray(fit["basis"]).T))
    curves["half_entry"]=.5*curves["entry"]
    return curves


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    actions=p.add_subparsers(dest="action",required=True)
    f=actions.add_parser("fit")
    for field in ("raw","results","output"):
        f.add_argument(field,type=Path)
    q=actions.add_parser("predict")
    q.add_argument("frozen",type=Path)
    q.add_argument("gene")
    q.add_argument("--identities", type=Path,
                   default=Path(__file__).resolve().parents[1]/"results/reentry_expression_identities.json.gz",
                   help="HGNC-to-source mapping for this frozen donor fit")
    q.add_argument("--hours",type=float,nargs="+",required=True)
    a=p.parse_args()
    if a.action=="fit":
        write_json(a.output,training(a.raw,a.results))
        print(digest(a.output))
    else:
        model=read_json(a.frozen)
        from reentry_identities import source_label
        if not all(np.isfinite(t) and 0<=t<=24 for t in a.hours):
            p.error("Choose times between 0 and 24 hours")
        identities=read_json(a.identities)
        if identities["donor_sha256"] != digest(a.frozen):
            p.error("Build a matching HGNC roster with reentry_identities.py and supply --identities")
        try:
            label=source_label(identities,a.gene)
        except ValueError as exc:
            p.error(str(exc))
        pred=methods(model,[model["genes"].index(label)])
        print(json.dumps({k:interpolate(GRID,v,a.hours)[0].tolist() for k,v in pred.items()},indent=2))

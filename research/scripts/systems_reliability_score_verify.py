"""Audit studies 670/672 with independent label parsing, arithmetic and bootstrap replay."""
import csv
from decimal import Decimal, localcontext
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_renewal_score_verify as previous
from scripts import systems_renewal_score_report as summary
from scripts.systems_reliability_score import (
    PROGRAMS, PROTOCOL, assessment_inputs, digest, receipt, require, resources, save, verified,
)

PRIOR = "f2f5b78505d301d85658ed4b2b9aa4beddc1f78b40ce50344a0a70870fa764e0"
TESTS = {
    "weighting": ["conservative","responsive","equal_weight","quality_weight","reverse_weight"],
    "references": ["no_reference","transcript_ref","conserved_ref","triple_ref","matched_ref"],
    "uncertainty": ["mean_only","uncorrected","prior_655"],
    "context": ["no_shared","strong_prior"],
    "turnover": ["native_clock","shuffle_clock","daily_clock"],
    "routing": ["unrouted"],
}


def membership(labels,names,quality):
    """Parse labels without the stored integer pair definitions or issuer grouping logic."""
    literal = previous.families(labels,names)
    older = set(labels[22:])
    old, new, cross, single, pair = [], [], [], [], []
    with localcontext() as ctx:
        ctx.prec = 2000
        q = Decimal.from_float(float(quality))
        w = q.sqrt()
        coefficients = dict(conservative=0, responsive=1, equal_weight=Decimal(".5"),
                            quality_weight=q, reverse_weight=1-w)
        for k in literal["field"]:
            name = names[k]
            if name in labels:
                a = b = name
                fraction = Decimal(1)
            else:
                pct, mix = name.split("%:")
                a,b = mix.split("+")
                fraction = Decimal(int(pct))/100
            n_old = int(a in older)+int(b in older)
            (old if n_old == 2 else cross if n_old == 1 else new).append(k)
            if a in coefficients and b in coefficients:
                weight = fraction*coefficients[a]+(1-fraction)*coefficients[b]
                if weight == w:
                    continue
            (single if a==b else pair).append(k)
    return dict(**literal,older=old,old_single=old[:171],old_pair=old[171:],
                current=new,cross=cross,corrected=single+pair,corrected_single=single,corrected_pair=pair)


def decide(trials):
    report = {}
    for family in ("field","older","corrected"):
        primary,omissions = {},{}
        for site, panels in trials.items():
            first = panels["primary"]
            primary[site] = first["n"] >= 1000 and first["draws"] == [16384,65536] and summary.established(first,family)
            omissions[site] = {key:summary.select(panel,family,16384)["gain"]>0
                               for key,panel in panels.items() if key!="primary"}
        report[family] = {"primary":primary,"omissions":omissions,
                          "pass":all(primary.values()) and all(all(r.values()) for r in omissions.values())}
    report["mechanism"] = {key:all(summary.established(p["primary"],model)
                                   for p in trials.values() for model in controls)
                           for key,controls in TESTS.items()}
    return report


def numerical(row):
    parsed = {}
    for k,v in row.items():
        if k in ("model","comparison","winner"):
            parsed[k] = v
        elif k == "omissions":
            parsed[k] = json.loads(v)
        elif k in ("draws","rivals","undefined"):
            parsed[k] = int(v)
        else:
            parsed[k] = float(v) if v else None
    return parsed


def archived(path,entry,names,groups,loss):
    """Check every table row. Sample fixed pairs for the full interval replay."""
    samples = list(range(193,len(names),997))
    selected = set(samples)
    checks = []
    n = 0
    with gzip.open(path,"rt") as compressed:
        rows = csv.DictReader(compressed)
        for count in entry["draws"]:
            needles = [r for r in entry["records"] if r["draws"] == count]
            for i, key in enumerate(names[1:]+list(groups),1):
                row = next(rows)
                require(row["comparison"] == key and row["model"] == names[0]
                        and int(row["draws"]) == count, "Changed comparison order or identity")
                if i < 193 or i >= len(names):
                    j = i-1 if i < 193 else i-len(names)+192
                    require(numerical(row) == needles[j], "Summary differs from full archive")
                if i < len(names):
                    require(abs(float(row["gain"]) - (loss[i]-loss[0])) < 2e-13, "Wrong fixed gain")
                if i in selected:
                    needles.append(numerical(row))
                n += 1
            checks.extend(needles)
        require(next(rows,None) is None,"Extra comparison")
    return n, samples, checks


def baseline(base,site,key,bank,names,ids):
    folder = base/"2026-12-18-systems-renewal-test"
    index = verified(folder/"SHA256SUMS",PRIOR)
    hashes = {p:h for h,p in (line.split("  ",1) for line in index.read_text().splitlines())}
    path, spec = site+"/"+key+".npz", site+"/field.json"
    old = receipt(folder/spec,hashes[spec])
    require([names[i] for i in ids] == old["names"], "Different 658 comparison set")
    with np.load(verified(folder/path,hashes[path])) as original:
        np.testing.assert_array_equal(original["counts"],bank["counts"])
        np.testing.assert_array_equal(original["chromosomes"],bank["chromosomes"])
        np.testing.assert_allclose(original["sums"],bank["sums"][:,ids],rtol=0,atol=1.e-11)
        for name in ("mae","bias","mse","pearson","direction"):
            np.testing.assert_allclose(original[name],bank[name][ids],rtol=0,atol=1.e-12,equal_nan=True)
        return float(np.max(np.abs(original["mae"]-bank["mae"][ids])))


def replay(root,pin,site,assay=None):
    """Direct metrics and grouped uncertainty checks are independent of 658 point/paired routines."""
    field,p,chrom,panels,prepared,pins = assessment_inputs(root,pin,site,assay)
    labels, names = field["labels"], field["names"]
    groups = membership(labels,names,prepared["programs"][site]["info"]["quality"])
    require(field["groups"] == groups and len(set(names)) == 55777,"Invalid competition")
    folder = root/"assessed"/site
    reports = {}
    for key,(target,mask) in panels.items():
        resources()
        path = folder/(key+".json")
        entry = json.loads(path.read_bytes())
        require(entry["prepared"] == pin and entry["assays"] == pins and entry["seed"] == 655
                and entry["site"] == site and entry["panel"] == key and entry["n"] == int(mask.sum())
                and entry["mask_sha256"] == sha256(mask).hexdigest(), "Changed assay")
        for name,expected in entry["files"].items():
            verified(folder/name,expected)
        with np.load(folder/(key+".npz")) as f:
            bank = dict(f)
        gap658 = None if site == "Turku" else baseline(root.parent,site,key,bank,names,groups["older"])
        n, samples, comparisons = archived(folder/(key+".csv.gz"),entry,names,groups,bank["mae"])
        indices = set(range(len(labels))) | set(samples)
        indices.update(names.index(r["winner"]) for r in entry["records"] if r["comparison"] in groups)
        direct = previous.direct(bank,labels,names,p[:,mask],target[mask],chrom[mask],sorted(indices))
        np.testing.assert_allclose(bank["mae"],bank["sums"].sum(0)/mask.sum(),rtol=0.,atol=1e-12)
        repeats = [16384]
        if key=="primary" and any(bank["mae"][0]<min(bank["mae"][groups[g]]) for g in ("field","corrected")):
            repeats.append(65536)
        require(entry["draws"] == repeats, "Invalid repeat schedule")
        extended = dict(groups, **{names[k]:[k] for k in samples})
        check = previous.intervals(bank["sums"],bank["counts"],names,extended,
                                   dict(entry,records=comparisons))
        reports[key] = dict(direct_gap=direct,direct=len(indices),archived=n,prior_gap=gap658,
                            receipt=digest(path),**check)
        print(site,key,n,direct,check["maximum_gap"],flush=True)
    save(folder/"verified.json", reports)


def report(root,study,pin):
    prepared = receipt(root/"fields/prepared.json",pin)
    require(prepared["study"] == study and prepared["plan"] == PROTOCOL[study],"Wrong study")
    trials, witnesses, points, comparisons = {}, {}, [], []
    for site in PROGRAMS[study]:
        folder = root/"assessed"/site
        traces = json.loads((folder/"verified.json").read_bytes())
        witnesses[site] = digest(folder/"verified.json")
        field = receipt(root/"fields"/(site+".json"),prepared["files"][site+".json"])
        keys = ["primary"] if site=="EMBL" else ["primary","omit1","omit2","omit3"]
        require(set(traces) == set(keys), "Incomplete assessment")
        trials[site] = {}
        for key in keys:
            entry = receipt(folder/(key+".json"),traces[key]["receipt"])
            trials[site][key] = entry
            names, groups = field["names"], field["groups"]
            for row in entry["records"]:
                comparisons.append(dict(site=site,panel=key,genes=entry["n"],**summary.shortened(row)))
            ids = set(range(len(field["labels"])))
            ids.update(names.index(r["winner"]) for r in entry["records"] if r["comparison"] in groups)
            with np.load(folder/(key+".npz")) as f:
                bank = dict(f)
            for i in sorted(ids):
                m = {k:float(bank[k][i]) if np.isfinite(bank[k][i]) else None
                     for k in ("mae","mse","pearson","bias","direction")}
                points.append(dict(site=site,panel=key,genes=entry["n"],name=names[i],
                                   first_identical=names[bank["alias"][i]],**m))
    info = {site:{k:dict(n=entry["n"],draws=entry["draws"],distinct=entry["distinct"],
                         best={g:entry["ties"][g] for g in ("field","older","corrected")})
                  for k,entry in collection.items()} for site,collection in trials.items()}
    summary.dump(root/"points.csv",points)
    summary.dump(root/"comparisons.csv",comparisons)
    save(root/"assessment.json",dict(study=study,plan=PROTOCOL[study],joint=prepared["joint"],
         prepared=pin,verification=witnesses,panels=info,decision=decide(trials),mechanism=TESTS,
         files={name:digest(root/name) for name in ("points.csv","comparisons.csv")}))
    print(digest(root/"assessment.json"),flush=True)


if __name__ == "__main__":
    resources()
    home = Path(sys.argv[2]).resolve()
    if sys.argv[1] == "replay":
        replay(home,*sys.argv[3:])
    elif sys.argv[1] == "report":
        report(home,int(sys.argv[3]),sys.argv[4])
    else:
        raise ValueError("Expected replay or report")

"""Study 695. Reconstruct comparison sets and verify independent replay against 670/672."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_assembly_score as s
from scripts import systems_renewal_score_verify as previous
from scripts import systems_renewal_score_report as summary
from scripts.systems_reliability_score_verify import numerical
from scripts.systems_reliability_score import digest, receipt, require, resources, save, verified

PRIOR = {670:"ac3173cba20025fd3178a56c09cdad8b005c93d851197350f40c40ec85df0026",
         672:"471615cf97c33eac21565fac1b96ac2e2ab1f9ddb78fd5b69915dda14c1c875b"}
TESTS = {"assembly":["asm_free","asm_shuffle","asm_geometric"],
         "timing":["asm_sustained","asm_recent","asm_reverse"],
         "context":["asm_no_context","asm_scramble_context"]}


def families(labels,names):
    """Classify by parsing labels independently of the issuer's integer definitions."""
    groups = previous.families(labels,names)
    older = set(labels[16:])
    added = set(labels[16:38])
    original = older-added
    for name in s.ORDER[4:]:
        groups[name] = []
    for k in groups["field"]:
        terms = {names[k]} if k < len(labels) else set(names[k].split("%:")[1].split("+"))
        if terms <= older:
            groups["older"].append(k)
            groups["old_single" if len(terms)==1 else "old_pair"].append(k)
            if terms <= original:
                groups["pre668"].append(k)
            if terms <= added:
                groups["added668"].append(k)
        elif terms.isdisjoint(older):
            groups["current"].append(k)
            if len(terms)==1:
                groups["current_single"].append(k)
        else:
            groups["cross"].append(k)
    groups["corrected"] = groups["field"].copy()
    return groups


def passed(panels,group):
    first = panels["primary"]
    return (first["n"]>=1000 and first["draws"]==[16384,65536] and summary.established(first,group)
            and all(summary.select(p,group,16384)["gain"]>0 for k,p in panels.items() if k!="primary"))


def decide(trials):
    report = {}
    for family in ("field","older"):
        passed_sites = {site:passed(panels,family) for site,panels in trials.items()}
        report[family] = dict(programs=passed_sites,two=sum(passed_sites.values())>=2)
    report["mechanism"] = {
        tag:{site:all(summary.established(p["primary"],model) for model in controls)
             for site,p in trials.items()} for tag,controls in TESTS.items()}
    return report


def archived(path,entry,names,groups,loss):
    """Check every table row. Sample fixed pairs for the full interval replay."""
    samples = list(range(209,len(names),997))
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
                if i < 209 or i >= len(names):
                    j = i-1 if i < 209 else i-len(names)+208
                    require(numerical(row) == needles[j], "Summary differs from full archive")
                if i < len(names):
                    require(abs(float(row["gain"]) - (loss[i]-loss[0])) < 2e-13, "Wrong fixed gain")
                if i in selected:
                    needles.append(numerical(row))
                n += 1
            checks.extend(needles)
        require(next(rows,None) is None,"Extra comparison")
    return n, samples, checks


def baseline(base,site,key,bank,names,ids,mask):
    """Independently verify every historical point against its earlier sealed score."""
    folder, stamp, _ = s.historical(base,site)
    prep = receipt(folder/"fields/prepared.json",stamp)
    old = receipt(folder/"fields"/(site+".json"),prep["files"][site+".json"])
    require([names[i] for i in ids]==old["names"], "Different 668 comparison set")
    doc = receipt(folder/"assessment.json",PRIOR[prep["study"]])
    path = folder/"assessed"/site
    traces = receipt(path/"verified.json",doc["verification"][site])
    panel = receipt(path/(key+".json"),traces[key]["receipt"])
    require(doc["prepared"]==stamp==panel["prepared"] and panel["mask_sha256"]==mask, "Different mask")
    source = verified(path/(key+".npz"),panel["files"][key+".npz"])
    with np.load(source) as original:
        np.testing.assert_array_equal(original["counts"],bank["counts"])
        np.testing.assert_array_equal(original["chromosomes"],bank["chromosomes"])
        np.testing.assert_allclose(original["sums"],bank["sums"][:,ids],rtol=0,atol=1.e-11)
        for name in ("mae","bias","mse","pearson","direction"):
            np.testing.assert_allclose(original[name],bank[name][ids],rtol=0,atol=1.e-12,equal_nan=True)
        return float(np.max(np.abs(original["mae"]-bank["mae"][ids])))


def replay(root,pin,site):
    """Direct metrics and grouped uncertainty checks are independent of 658 point/paired routines."""
    field,p,chrom,panels,pins = s.inputs(root,pin,site)
    labels, names = field["labels"], field["names"]
    groups = families(labels,names)
    require(field["groups"] == groups and len(set(names)) == 65417,"Invalid competition")
    folder = root/"assessed"/site
    reports = {}
    for key,(target,mask) in panels.items():
        resources()
        path = folder/(key+".json")
        entry = json.loads(path.read_bytes())
        require(entry["joint"] == s.LOCK and entry["prepared"] == pin and entry["assays"] == pins and entry["seed"] == 655
                and entry["site"] == site and entry["panel"] == key and entry["n"] == int(mask.sum())
                and entry["mask_sha256"] == sha256(mask).hexdigest(), "Changed assay")
        for name,expected in entry["files"].items():
            verified(folder/name,expected)
        with np.load(folder/(key+".npz")) as f:
            bank = dict(f)
        prior = baseline(root.parent,site,key,bank,names,groups["older"],entry["mask_sha256"])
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
        reports[key] = dict(direct_gap=direct,direct=len(indices),archived=n,prior_gap=prior,
                            receipt=digest(path),**check)
        print(site,key,n,direct,check["maximum_gap"],flush=True)
    save(folder/"verified.json", reports)


def report(root,pin):
    prepared = receipt(root/"fields/prepared.json",pin)
    require(prepared["study"]==695 and prepared["plan"]==s.PLAN and prepared["code"]==s.code(),"Wrong study")
    trials, witnesses, points, comparisons = {}, {}, [], []
    field = receipt(root/"fields/roster.json",prepared["roster"])
    for site in s.SITES:
        folder = root/"assessed"/site
        traces = json.loads((folder/"verified.json").read_bytes())
        witnesses[site] = digest(folder/"verified.json")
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
            with np.load(verified(folder/(key+".npz"),entry["files"][key+".npz"])) as f:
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
    save(root/"assessment.json",dict(study=695,plan=s.PLAN,joint=prepared["lock"],
         prepared=pin,verification=witnesses,panels=info,decision=decide(trials),mechanism=TESTS,
         files={name:digest(root/name) for name in ("points.csv","comparisons.csv")}))
    print(digest(root/"assessment.json"),flush=True)


if __name__ == "__main__":
    sys.addaudithook(s.protect(True))
    resources()
    home = Path(sys.argv[2]).resolve()
    if sys.argv[1] == "replay":
        replay(home,*sys.argv[3:])
    elif sys.argv[1] == "report":
        report(home,sys.argv[3])
    else:
        raise ValueError("Expected replay or report")

"""Independent numerical replay of the locked 658 assessment from grouped losses."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from scripts.systems_renewal_score import read_packets, save, verified, LOCK, ASSAYS


def families(labels,names):
    """Infer arm membership from names without consulting the assessment flags."""
    singles = list(range(1,len(labels)))
    pairs, own = [], []
    for k in range(len(labels),len(names)):
        components = names[k].split("%:")[1].split("+")
        (own if labels[0] in components else pairs).append(k)
    return dict(field=sorted(singles+pairs),single=singles,pair=pairs,own_pairs=own)


def direct(bank,labels,names,x,y,chrom,indices):
    groups = sorted(set(chrom))
    positions = [np.flatnonzero(chrom == c) for c in groups]
    np.testing.assert_array_equal(bank["counts"],list(map(len,positions)))
    gap = 0.
    for i in indices:
        if i < len(labels):
            p = x[i]
        else:
            tag, pair = names[i].split("%:")
            a,b = [x[labels.index(key)] for key in pair.split("+")]
            w = int(tag)//25
            p = (w*a + (4-w)*b)*.25
        diff = p-y
        nz = y != 0
        correct = (np.sign(p[nz]) == np.sign(y[nz])).sum() + .5*(p[nz]==0).sum()
        reference = dict(mae=np.mean(abs(diff)),mse=np.mean(diff**2),bias=diff.mean(),
                         direction=correct/nz.sum() if nz.any() else np.nan,
                         pearson=np.corrcoef(y,p)[0,1] if np.ptp(p) and np.ptp(y) else np.nan)
        errors = [abs(diff[idx]).sum() for idx in positions]
        expected = np.array(errors + list(reference.values()))
        actual = np.r_[bank["sums"][:,i],[bank[k][i] for k in reference]]
        np.testing.assert_allclose(actual,expected,rtol=0.,atol=1.e-10,equal_nan=True)
        gap = max(gap,float(np.nanmax(abs(actual-expected))))
    return gap


def reduce_contest(sums,ids):
    """Only remove arms dominated on every chromosome by another eligible arm."""
    live = np.array(ids)
    order = live[np.argsort(sums[:,live].sum(0),kind="stable")]
    for j in order[:64]:
        if j in live:
            live = live[(live==j) | (sums[:,live] < sums[:,j,None]).any(0)]
    return live


def intervals(sums,counts,names,groups,record):
    """Regenerate draws with direct multiplicity histograms and independently rank risks."""
    width = len(counts)
    retained = {k:reduce_contest(sums,ids) for k,ids in groups.items()}
    key_to_index = {name:i for i,name in enumerate(names)}
    pending = list(names[1:1+len(groups["single"])]) + list(groups)
    gap = 0.
    for draws in record["draws"]:
        samples = np.random.default_rng(655).integers(width,size=(draws,width))
        weights = np.array([np.bincount(v,minlength=width) for v in samples],dtype=float)
        denom = weights @ counts
        drops = counts.sum()-counts
        point = sums.sum(0)/counts.sum()
        omissions = (sums.sum(0)-sums)/drops[:,None]
        own = weights @ sums[:,0]/denom
        records = [row for row in record["records"] if row["draws"] == draws]
        if [r["comparison"] for r in records] != pending:
            raise AssertionError("Missing or repeated comparison")
        for row in records:
            name = row["comparison"]
            ids = groups[name] if name in groups else [key_to_index[name]]
            use = retained.get(name,ids)
            if row["rivals"] != len(ids) or row["winner"] not in [names[k] for k in ids]:
                raise AssertionError("Wrong comparator")
            minimum = point[ids].min()
            best = np.full(draws,np.inf)
            for start in range(0,len(use),48):
                candidate = weights @ sums[:,use[start:start+48]]
                np.minimum(best,candidate.min(1),out=best)
            best /= denom
            gain = best-own
            # Explicit resampling of the first 32 unpruned draws checks the deletion criterion.
            if name in groups:
                replay = weights[:32] @ sums[:,ids]
                np.testing.assert_allclose(best[:32],replay.min(1)/denom[:32],rtol=0.,atol=1e-12)
            candidate = [row["loss"],row["rival_loss"],row["gain"],point[key_to_index[row["winner"]]]]
            truth = [point[0],minimum,minimum-point[0],minimum]
            if minimum:
                candidate.append(row["gain_pct"])
                truth.append(100*(minimum-point[0])/minimum)
            elif row["gain_pct"] is not None:
                raise AssertionError("Undefined relative effect")
            if row["undefined"] != int((best==0.).sum()):
                raise AssertionError("Undefined count changed")
            for tag,tail in [("95",2.5),("97_5",1.25)]:
                for suffix,series in [("",gain),("_pct",100*gain/best if best.min()>0 else None)]:
                    keys = [k+suffix+"_"+tag for k in ["lower","upper"]]
                    if series is None:
                        if any(row[k] is not None for k in keys):
                            raise AssertionError("Undefined percentage")
                    else:
                        candidate.extend(row[k] for k in keys)
                        truth.extend(np.percentile(series,[tail,100-tail]))
            candidate.extend(row["omissions"])
            truth.extend(omissions[:,ids].min(1) - omissions[:,0])
            np.testing.assert_allclose(candidate,truth,atol=1.e-9,rtol=0.)
            gap = max(gap,float(np.max(abs(np.array(candidate)-truth))))
    return dict(maximum_gap=gap,retained={k:len(v) for k,v in retained.items()},
                reselected_draws=sum(record["draws"]),comparisons=len(record["records"]))


def verify(base,root,site):
    labels,p,chrom,rosters = read_packets(base,site)
    field = json.loads((root/"field.json").read_bytes())
    names = field["names"]
    groups = families(labels,names)
    if field["groups"]!=groups or labels!=field["labels"] or len(set(names))!=43776:
        raise AssertionError("Incorrect comparison families")
    reports = {}
    for key,(target,mask,center) in rosters.items():
        while subprocess.check_output(["/usr/sbin/sysctl","-n","kern.memorystatus_vm_pressure_level"],
                                      text=True).strip() != "1":
            time.sleep(8)
        entry = json.loads((root/(key+".json")).read_bytes())
        if (entry["n"] != int(mask.sum()) or entry["mask_sha256"] != sha256(mask).hexdigest()
                or entry["lock"] != LOCK or entry["assays"] != ASSAYS):
            raise AssertionError("Invalid panel or source mask")
        for name,pin in entry["files"].items():
            verified(root/name,pin)
        y,x = target[mask],p[:,mask]
        if center:
            y = y - np.quantile(y,.5)
            x = x - np.quantile(x,.5,axis=1)[:,None]
        with np.load(root/(key+".npz")) as f:
            bank = dict(f)
        indices = set(range(len(labels)))
        indices.update(names.index(r["winner"]) for r in entry["records"] if r["comparison"] in groups)
        indices.update(range(191,len(names),337))
        gap = direct(bank,labels,names,x,y,chrom[mask],sorted(indices))
        checked = intervals(bank["sums"],bank["counts"],names,groups,entry)
        np.testing.assert_allclose(bank["mae"],bank["sums"].sum(0)/len(y),rtol=0.,atol=1e-12)
        repeats = [16384,65536] if (key == "primary" and
                   bank["mae"][0]<min(bank["mae"][groups["field"]])) else [16384]
        if repeats != entry["draws"]:
            raise AssertionError("Invalid draw count")
        expected = names[1:] if key=="primary" else labels[1:]
        n = 0
        with gzip.open(root/(key+".csv.gz"),"rt") as compressed:
            rows = csv.DictReader(compressed)
            for count in repeats:
                for name in expected + list(groups):
                    row = next(rows)
                    if row["comparison"] != name or int(row["draws"]) != count:
                        raise AssertionError("Comparison archive changed")
                    n += 1
            if next(rows,None) is not None:
                raise AssertionError("Extraneous records")
        reports[key] = dict(direct_gap=gap,direct=len(indices),archived=n,**checked)
        print(site,key,reports[key],flush=True)
    save(root/"verified.json",reports)


if __name__ == "__main__":
    verify(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])

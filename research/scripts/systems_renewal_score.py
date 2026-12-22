"""Study 658. Paired, gene-weighted assessment of the locked 655 protein field."""
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import numpy as np

from vhcell.systems_field import build_field, _summaries

ROOT = Path(__file__).resolve().parents[1]
PLAN = "7cd2cb14c4a94ec5de0230bf4fa47c293c964764bbd435d9d746f598842ca144"
LOCK = "9b644aeb1fa4ed3a122e9824916136f450385876b894d7c005d5adea1d0f5fed"
ATLAS = "76e14ddd6fca9a825ed1c05b23a8cd18686de99632b64228cc871156573efd62"
REFERENCE = "96c3caf903e1b143965fa2896dd22c2168c9410be963636f35d1993f2b01d0be"
ASSAYS = {"Boston":"4cede85f86b0571704853d903137220dd5e98d284781da22e56529c4fc653d7b",
          "EMBL":"fb3b84f11ba2136075c2313921e87eb1f49ab7d987b54d43108b98bf2aa059a7"}
CONTRASTS = {"Boston":"T2 minus T0 within r1, r2 and r3",
             "EMBL":"author proteomics limma TGF minus ctrl at 24 h"}
CODE = ["docs/repeat_systems_renewal_test_plan.md", "scripts/systems_renewal_score.py",
        "tests/test_systems_renewal_score.py","src/vhcell/systems_comparison.py",
        "src/vhcell/systems_field.py"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verified(path, pin):
    require(digest(path) == pin, "Changed input "+str(path))
    return path


def receipt(path, pin):
    return json.loads(verified(path,pin).read_bytes())


def validate(packet, genes, site):
    y = packet["log2fc"]
    require(y.shape == (len(genes),1) and y.dtype == np.float64 and not np.isinf(y).any()
            and np.array_equal(packet["genes"], genes) and np.array_equal(packet["minutes"],[1440])
            and packet["valid"].dtype == bool and np.array_equal(packet["valid"], np.isfinite(y)),
            "Incorrect measurement axis, scale or validity")
    if site == "Boston":
        for key,prefix in [("log2fc",""),("raw","raw_"),("centered","centered_")]:
            plex = packet[prefix+"replicates"]
            require(plex.shape == (len(y),3) and np.array_equal(plex.mean(1,keepdims=True),
                    packet[key],equal_nan=True), "Incorrect plex means")
        raw = packet["raw_replicates"]
        np.testing.assert_array_equal(packet["centered_replicates"],raw-np.nanmedian(raw,axis=0))


def read_packets(base, site):
    """Authenticate both programs and their forecasts before accessing score-only files."""
    path = lambda name: base / ("2026-12-18-systems-"+name)
    forecasts, source = path("renewal"), path("tgfb-reference")
    verified(ROOT/"docs/repeat_systems_renewal_test_plan.md",PLAN)
    verified(path("renewal-test")/"plan.md",PLAN)
    verified(path("renewal-test")/"analysis_conventions.md",
             "7061e103009df135f4a3f418bf9ea3d06f22f88c9bccc64dc80c58e6f98b1adf")
    verified(ROOT/"docs/systems_tgfb_reference_plan.md",REFERENCE)
    lock = receipt(forecasts/"forecast_lock.json",LOCK)
    verified(ROOT/"docs/repeat_systems_renewal_plan.md",lock["plan"])
    labels = lock["methods"]
    require(lock["score"] == PLAN and lock["study"] == 655 and lock["method"] == labels[0]
            == "renewal" and len(labels) == len(set(labels)) == 171,"Changed comparison field")
    atlas = path("atlas")/"issued"
    meta = receipt(atlas/"issued.json",ATLAS)["files"]["metadata.npz"]
    with np.load(verified(atlas/"metadata.npz",meta)) as f:
        genes, chrom, modeled = f["genes"], f["chromosome"], f["modeled"]
    require(len(set(genes)) == len(genes) == 19301 and modeled.sum() == 6486, "Axis changed")
    valid = {}
    for program, pins in lock["forecasts"].items():
        folder = forecasts/"predict"/program
        issued = receipt(folder/"issued.json",pins["issue"])
        initial = receipt(forecasts/"infer"/program/"issued.json",pins["inputs"])
        rna = receipt(source/"inputs"/(program+".json"),issued["inputs"]["design"])
        require(issued["program"] == initial["program"] == program and issued["stage"] == "predict"
                and issued["plan"] == initial["plan"] == lock["plan"] and issued["methods"] == labels
                and issued["inputs"]["atlas/issued/metadata.npz"] == meta
                and issued["inputs"]["first"] == pins["inputs"] and initial["stage"] == "infer"
                and issued["files"]["protein.npz"] == pins["forecasts"]
                and rna["files"][program+".npz"] == pins["response"] == issued["inputs"]["rna"],
                "Wrong 655 provenance")
        with np.load(verified(source/"inputs"/(program+".npz"),pins["response"])) as f:
            validate(f,genes,"RNA")
            x = f["log2fc"][:,0]
            valid[program] = np.isfinite(x)
        with np.load(verified(folder/"protein.npz",pins["forecasts"])) as f:
            p = f["predictions"]
            require(f["names"].tolist() == labels and f["minutes"].tolist() == [1440]
                    and np.array_equal(genes,f["genes"]) and np.array_equal(valid[program],f["valid"])
                    and p.shape == (171,len(genes)) and p.dtype == np.float64
                    and np.isfinite(p).all() and not p[:,~valid[program]].any()
                    and not p[labels.index("zero")].any(),"Invalid prediction matrix")
            np.testing.assert_array_equal(p[labels.index("raw_1000")],np.nan_to_num(x))
            if program == site:
                forecasts_here = p
    require(set(valid) == set(ASSAYS) and site in valid,"Missing program")
    truth = {}
    for program, pin in ASSAYS.items():
        folder = source/"score_only"
        assay = receipt(folder/(program+".json"),pin)
        require(assay["site"] == program and assay["study"] == 652 and assay["plan"] == REFERENCE
                and assay["forecast"] == LOCK and assay["design"]["assay"] == "whole-cell TMT"
                and assay["design"]["contrasts"] == CONTRASTS[program],"Wrong protein endpoint")
        name = program+".npz"
        with np.load(verified(folder/name,assay["files"][name])) as f:
            validate(f,genes,program)
            truth[program] = dict(f)
    return labels,forecasts_here,chrom,panels(site,truth,valid,modeled)


def panels(site, truth, valid, modeled):
    protein = truth[site]
    y = protein["log2fc"][:,0]
    both = {k:valid[k] & np.isfinite(v["log2fc"][:,0]) for k,v in truth.items()}
    paired = both[site]
    roster = dict(primary=(y,paired,False), all=(y,np.isfinite(y),False),
                  intersection=(y,both["Boston"] & both["EMBL"],False),
                  modeled=(y,paired & modeled,False), diagnostic=(y,paired,True))
    if site == "Boston":
        plex = protein["replicates"]
        for j in range(3):
            roster[f"plex{j+1}"] = plex[:,j],paired,False
            roster[f"omit{j+1}"] = np.delete(plex,j,1).mean(1),paired,False
        common = paired & np.isfinite(protein["raw"][:,0])
        roster["author_common"] = y,common,False
        for key in ["raw","centered"]:
            z = protein[key][:,0]
            raw = np.isfinite(z)
            roster[key+"_all"] = z,raw,False
            roster[key+"_matched"] = z,raw & valid[site],False
            roster[key+"_common"] = z,common,False
    return roster


def prepare(y, p, mask, center):
    target, values = y[mask],p[:,mask]
    require(len(target)>0 and np.isfinite(target).all(),"Missing panel observation")
    if center:
        return target-np.median(target), values-np.median(values,axis=1,keepdims=True)
    return target,values


def groups(labels,spec):
    require(labels[0] == "renewal","Unexpected nominee position")
    parts = dict(field=[],single=[],pair=[],own_pairs=[])
    for k,(i,j,_) in enumerate(spec[1:],1):
        if i == 0:
            parts["own_pairs"].append(k)
        else:
            parts["field"].append(k)
            parts["pair" if i != j else "single"].append(k)
    return parts


def points(y,p,chrom,spec,chunk=32):
    """Compute every mixture's diagnostics and chromosome totals in bounded blocks."""
    order = np.argsort(chrom,kind="stable")
    _,first,counts = np.unique(chrom[order],return_index=True,return_counts=True)
    truth, predictions = y[order],np.ascontiguousarray(p[:,order])
    sums = np.empty((len(first),len(spec)))
    metrics = {k:np.full(len(spec),np.nan) for k in ("bias","mse","direction","pearson")}
    aliases,seen = [],{}
    centered = truth-truth.mean()
    signs = np.sign(truth)
    nonzero = np.count_nonzero(signs)
    norm = np.linalg.norm(centered) if np.ptp(truth) else 0.
    for start in range(0,len(spec),chunk):
        rows = slice(start,min(start+chunk,len(spec)))
        block = np.stack([w*predictions[i]+(1-w)*predictions[j] for i,j,w in spec[rows]])
        block[block == 0.] = 0.
        for vector in block:
            aliases.append(seen.setdefault(sha256(vector).digest(),len(aliases)))
        if nonzero:
            metrics["direction"][rows] = .5 + .5*(np.sign(block) @ signs)/nonzero
        diff = block-truth
        metrics["bias"][rows] = np.mean(diff,axis=1)
        metrics["mse"][rows] = np.einsum("ij,ij->i",diff,diff)/len(truth)
        sums[:,rows] = np.add.reduceat(np.abs(diff),first,axis=1).T
        varies = np.ptp(block,axis=1) > 0
        block -= block.mean(1,keepdims=True)
        scale = np.linalg.norm(block,axis=1)*norm
        np.divide(block @ centered,scale,out=metrics["pearson"][rows],where=varies & (scale > 0))
    metrics["mae"] = sums.sum(0)/len(y)
    return sums,counts,metrics,np.array(aliases)


def paired(sums,counts,names,families,draws,all_fixed,chunk=96):
    """Reselect the full, individual, pair and own-pair winners for every draw."""
    width = len(counts)
    require(width >= 2 and np.min(counts)>0 and np.isfinite(sums).all(),"Missing groups")
    picks = np.random.default_rng(655).integers(width,size=(draws,width))
    weights = np.zeros((1+width+draws,width))
    weights[0] = 1
    weights[1:1+width] = 1-np.eye(width)
    np.add.at(weights[-draws:],(np.arange(draws)[:,None],picks),1)
    denom = weights @ counts
    own = (weights @ sums[:,0])/denom
    membership = np.zeros((len(names),len(families)),bool)
    for j,ids in enumerate(families.values()):
        membership[ids,j] = True
    minima = np.full((len(own),len(families)),np.inf)
    winners = [None]*len(families)
    for start in range(1,len(names),chunk):
        sl = slice(start,min(start+chunk,len(names)))
        values = (sums[:,sl].T @ weights.T)/denom
        active = len(values) if all_fixed else int(membership[sl,1].sum())
        if active:
            labels = names[start:start+active]
            yield from _summaries(labels,own,values[:active].T,labels,[1]*active,width,draws,"renewal")
        for j,keep in enumerate(membership[sl].T):
            if not keep.any():
                continue
            idx = np.flatnonzero(keep)
            candidate = idx[np.argmin(values[idx,0])]
            if values[candidate,0]<minima[0,j]:
                winners[j] = names[start+candidate]
            sample = values if keep.all() else values[keep]
            np.minimum(minima[:,j],sample.min(0),out=minima[:,j])
    yield from _summaries(list(families),own,minima,winners,
                          [len(v) for v in families.values()],width,draws,"renewal")


def save(path, record):
    with path.open("x") as stream:
        json.dump(record,stream,sort_keys=True,allow_nan=False,separators=(",",":"))
        stream.write("\n")


def panel(out,key,y,p,chrom,names,spec,families,primary,draws=16384):
    sums,counts,metrics,alias = points(y,p,chrom,spec)
    files = [out/(key+".npz"),out/(key+".csv.gz")]
    with files[0].open("xb") as stream:
        np.savez_compressed(stream,chromosomes=np.unique(chrom),counts=counts,sums=sums,
                            alias=alias,**metrics)
    mae = metrics["mae"]
    repeats = [draws]
    if primary and mae[0] < np.min(mae[families["field"]]):
        repeats.append(65536)
    ties = {}
    for family, ids in families.items():
        minimum = min(mae[ids])
        ties[family] = dict(exact=[names[i] for i in ids if mae[i] == minimum],
                            near=[names[i] for i in ids if 0 < mae[i]-minimum <= 1e-12])
    recorded = []
    with files[1].open("xb") as stream, gzip.GzipFile(
            fileobj=stream,mode="wb",mtime=0,compresslevel=2) as compressed, io.TextIOWrapper(
            compressed,encoding="utf-8",newline="") as text:
        writer = None
        for n in repeats:
            for row in paired(sums,counts,names,families,n,primary):
                if writer is None:
                    writer = csv.DictWriter(text,fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                if row["comparison"] in families or row["comparison"] in names[1:len(p)]:
                    recorded.append(row)
                if row["comparison"] == "field":
                    print(key,len(y),n,row["winner"],row["gain_pct"],row["lower_pct_97_5"],
                          row["upper_pct_97_5"],flush=True)
    return dict(n=len(y),nonzero=int(np.count_nonzero(y)),distinct=len(set(alias)),ties=ties,
                draws=repeats,chromosomes=np.unique(chrom).tolist(),counts=counts.tolist(),
                files={f.name:digest(f) for f in files},records=recorded)


def run(base,out,site,stage):
    import subprocess
    import time
    def normal():
        while subprocess.check_output(["/usr/sbin/sysctl","-n","kern.memorystatus_vm_pressure_level"],
                                      text=True).strip() != "1":
            time.sleep(8)
    normal()
    code = {k:digest(ROOT/k) for k in CODE}
    labels,p,chrom,rosters = read_packets(base,site)
    names,spec = build_field(labels)
    families = groups(labels,spec)
    require(stage in ("primary","secondary") and len(names)==43776,"Invalid assessment stage")
    out.mkdir(exist_ok=True)
    if stage == "primary":
        save(out/"field.json",dict(labels=labels,names=names,definitions=spec,groups=families))
    else:
        require(json.loads((out/"field.json").read_bytes())["names"] == names,"Changed label order")
    print("Verified",site,len(names),stage,flush=True)
    for key,(target,mask,center) in rosters.items():
        if (key == "primary") != (stage == "primary"):
            continue
        normal()
        report = out/(key+".json")
        if report.exists():
            previous = json.loads(report.read_bytes())
            require(previous["code"] == code and previous["site"] == site and previous["panel"] == key
                    and previous["lock"] == LOCK and previous["assays"] == ASSAYS,"Invalid resume")
            for name,pin in previous["files"].items():
                verified(out/name,pin)
            continue
        y,values = prepare(target,p,mask,center)
        entry = panel(out,key,y,values,chrom[mask],names,spec,families,key=="primary")
        for path,pin in code.items():
            verified(ROOT/path,pin)
        save(report,dict(study=658,site=site,panel=key,seed=655,lock=LOCK,assays=ASSAYS,
                         code=code,mask_sha256=sha256(mask).hexdigest(),center=center,**entry))


if __name__ == "__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])

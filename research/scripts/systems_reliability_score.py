"""Study 670 historical assessment and the separately locked 672 transfer."""
import csv
from fractions import Fraction
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_renewal_score as old
from scripts.systems_renewal_score import digest, receipt, require, save, verified
from scripts.systems_site_kinetics_score import resources
from vhcell.systems_field import build_field
from vhcell.systems_reliability import CONTROLS

ROOT = Path(__file__).resolve().parents[1]
PLAN = "d0f017a12824dedb8c38d000584ca8e8a355e5b3d753fe7f789e0760c105d8a9"
TRANSFER = "60c5d885a6443413d0380a57e812dfa363701cf055d5a9803ea1ae7ab1258949"
ISSUE = "2d39c7544be034c2a40100356b197693ba2880c59629fecdb0f7b2f6b39b384c"
PROTEIN = "f11d84857740fb17b1d9d64767c438444363b2401f9ab14a08d73aef7e700864"
T_INPUT = "d47138bc6fc27cc906c900662507e04922a0e28222dc14d5f83db1365b052c6e"
T_RNA = "1540184d062513e8ea83620644507dac2fcb7f6d39d69016daf23d6cfcd7eaf6"
PROTOCOL = {670: PLAN, 672: TRANSFER}
PROGRAMS = {670: ("Boston", "EMBL"), 672: ("Turku",)}
CODE = ("scripts/systems_reliability_score.py", "tests/test_systems_reliability_score.py",
        "scripts/systems_renewal_score.py", "scripts/systems_site_kinetics_score.py",
        "src/vhcell/systems_comparison.py", "src/vhcell/systems_field.py",
        "src/vhcell/systems_reliability.py")


def copy_of_nominee(i, j, weight, quality):
    """Check a+b sqrt(D)=0 exactly, without a tolerance on predicted values."""
    if max(i, j) >= 6:
        return False
    d = Fraction(quality)
    coeff = [(0,1), (0,0), (1,0), (Fraction(1,2),0), (d,0), (1,-1)]
    w = Fraction(weight)
    a = w*coeff[i][0] + (1-w)*coeff[j][0]
    b = w*coeff[i][1] + (1-w)*coeff[j][1] - 1
    return (a == 0 and (b == 0 or d == 0)) or (a*b < 0 and a*a == b*b*d)


def groups(spec, quality):
    parts = dict(field=[], single=[], pair=[], own_pairs=[], older=[], old_single=[], old_pair=[],
                 current=[], cross=[], corrected=[], corrected_single=[], corrected_pair=[])
    removed = []
    for k, (i, j, weight) in enumerate(spec[1:], 1):
        if i == 0:
            parts["own_pairs"].append(k)
            continue
        category = "single" if i == j else "pair"
        parts["field"].append(k)
        parts[category].append(k)
        if i >= len(CONTROLS):
            parts["older"].append(k)
            parts["old_" + category].append(k)
        else:
            parts["current" if j < len(CONTROLS) else "cross"].append(k)
        if copy_of_nominee(i, j, weight, quality):
            removed.append(k)
        else:
            parts["corrected"].append(k)
            parts["corrected_" + category].append(k)
    return parts, removed


def equations(p, valid, info):
    q, w = info["quality"], info["weight"]
    require(0 <= q <= 1 and w == np.sqrt(q) and 0 <= info["precision"] < .001
            and p.shape == (193,len(valid)) and p.dtype == np.float64 and np.isfinite(p).all()
            and valid.dtype == bool and not p[:,~valid].any(), "Invalid forecast or reliability index")
    for mode, alpha in enumerate((w,0.,1.,.5,q,1-w)):
        require(np.array_equal(p[mode], (1-alpha)*p[1]+alpha*p[2]), "Incorrect branch arithmetic")


def paired_panels(y, pairs, valid):
    require(pairs.shape == (len(y),3) and np.array_equal(np.isfinite(pairs),np.repeat(
            np.isfinite(y)[:,None],3,1)) and not np.isinf(pairs).any()
            and np.allclose(pairs.mean(1),y,atol=1.e-12,rtol=0,equal_nan=True), "Invalid paired assay")
    mask = valid & np.isfinite(y)
    panels = {"primary": (y, mask)}
    for j in range(3):
        panels["omit"+str(j+1)] = np.delete(pairs,j,1).mean(1), mask
    return panels


def check_joint(doc):
    require(doc["study"] == 668 and doc["method"] == "reliability" and doc["plan"] == ISSUE
            and set(doc["forecasts"]) == {"Boston","EMBL","Turku"}, "Incomplete joint lock")


def code():
    return {path:digest(ROOT/path) for path in CODE}


def prior_bank(base, site, doc, names, p, valid, genes):
    prior = base / "2026-12-18-systems-renewal"
    registry = receipt(prior/"forecast_lock.json", old.LOCK)
    require(names[22:] == registry["methods"] and names[:22] == list(CONTROLS), "Changed labels")
    if site != "Turku":
        pins = registry["forecasts"][site]
        require(doc["inputs"]["prior"] == pins["forecasts"]
                and doc["inputs"]["prior_receipt"] == pins["issue"]
                and doc["inputs"]["rna"] == pins["response"], "Different 655 source")
        with np.load(verified(prior/"predict"/site/"protein.npz",pins["forecasts"])) as f:
            require(f["names"].tolist() == names[22:] and np.array_equal(f["genes"], genes)
                    and f["minutes"].tolist() == [1440] and np.array_equal(f["valid"], valid)
                    and np.array_equal(f["predictions"],p[22:]), "655 forecasts changed")


def forecast(base, joint, site):
    """Verify inputs and sealed output. This function never reads an assay file."""
    root = base/"2026-12-18-systems-reliability"
    pins = joint["forecasts"][site]
    folder = root/"predict"/site
    doc = receipt(folder/"issued.json", pins["issue"])
    require(doc["study"] == 668 and doc["stage"] == "predict" and doc["plan"] == ISSUE
            and doc["program"] == site and doc["nominee"] == "reliability"
            and doc["files"]["protein.npz"] == pins["forecasts"]
            and doc["valid"] == pins["rna"] and doc["inputs"]["rna"] == pins["response"],
            "Mismatched issuer or mask")
    atlas = base/"2026-12-18-systems-atlas/issued"
    meta = receipt(atlas/"issued.json",old.ATLAS)["files"]["metadata.npz"]
    require(doc["inputs"]["atlas/issued/metadata.npz"] == meta, "Gene catalog changed")
    with np.load(verified(atlas/"metadata.npz",meta)) as f:
        genes, chrom = f["genes"], f["chromosome"]
    source = "turku" if site == "Turku" else "tgfb-reference"
    inputs = base/("2026-12-18-systems-"+source)/"inputs"
    if site == "Turku":
        require(doc["inputs"]["design"] == T_INPUT and pins["response"] == T_RNA, "Wrong 667 input")
    verified(inputs/(site+".json"),doc["inputs"]["design"])
    with np.load(verified(inputs/(site+".npz"),pins["response"])) as f:
        old.validate(f, genes, "RNA")
        rna = f["log2fc"][:,0]
    valid = np.isfinite(rna)
    with np.load(verified(folder/"protein.npz",pins["forecasts"])) as f:
        names, p = f["names"].tolist(), f["predictions"]
        require(f["minutes"].tolist() == [1440] and np.array_equal(f["genes"], genes)
                and len(set(genes)) == 19301 and len(set(names)) == len(names) == 193
                and names == doc["methods"] and np.array_equal(f["valid"],valid)
                and valid.sum() == pins["rna"] and not p[names.index("zero")].any()
                and np.array_equal(p[names.index("raw_1000")],np.nan_to_num(rna)), "Invalid prediction axis")
        for key in ("posterior_variance","posterior_mean"):
            v = f[key]
            require(v.shape == valid.shape and np.isfinite(v).all() and not v[~valid].any()
                    and (key != "posterior_variance" or np.min(v) >= 0), "Invalid moments")
    prior_bank(base, site, doc, names, p, valid, genes)
    info = doc["info"]
    require(info["quality"] == max(0.,1-(info["reference"]/info["scale"])**2), "Quality mismatch")
    equations(p, valid, info)
    return names, p, valid, genes, chrom, info


def preflight(root, study, pin):
    """Write all weights, field groups and symbolic exclusions before scoring."""
    base = root.parent
    verified(root/"plan.md", PROTOCOL[study])
    verified(ROOT/"docs/repeat_systems_reliability_plan.md",ISSUE)
    verified(ROOT/"docs/repeat_systems_reliability_test_plan.md",PLAN)
    verified(ROOT/"docs/repeat_systems_reliability_transfer_plan.md",TRANSFER)
    lock = receipt(base/"2026-12-18-systems-reliability/forecast_lock.json",pin)
    check_joint(lock)
    out = root/"fields"
    out.mkdir()
    stamps = code()
    files, metadata = {}, {}
    for site in PROGRAMS[study]:
        resources()
        labels, p, _, _, _, info = forecast(base, lock, site)
        names, spec = build_field(labels)
        parts, removed = groups(spec, info["quality"])
        require(len(names) == 55777 and len(parts["field"]) == 55200 and len(parts["older"]) == 43776,
                "Incomplete contest")
        for k in removed:
            i,j,w = spec[k]
            np.testing.assert_allclose(w*p[i]+(1-w)*p[j],p[0],rtol=0,atol=2.e-15)
        path = out/(site+".json")
        save(path,dict(labels=labels,names=names,definitions=spec,groups=parts))
        files[path.name] = digest(path)
        metadata[site] = dict(issue=lock["forecasts"][site],info=info,removed=[names[k] for k in removed],
                              counts={key:len(ids) for key,ids in parts.items()})
    require(code() == stamps, "Implementation changed")
    save(out/"prepared.json",dict(study=study,plan=PROTOCOL[study],joint=pin,code=stamps,
                                  files=files,programs=metadata))
    print(digest(out/"prepared.json"),flush=True)


def assessment_inputs(root, pin, site, assay=None):
    """Require the sealed preflight before any historical or transfer protein access."""
    base, path = root.parent, root/"fields"
    prepared = receipt(path/"prepared.json",pin)
    study = prepared["study"]
    verified(root/"plan.md", PROTOCOL[study])
    require(prepared["plan"] == PROTOCOL[study] and prepared["code"] == code()
            and set(prepared["programs"]) == set(PROGRAMS[study]) and site in PROGRAMS[study],
            "Unsealed program or code")
    lock = receipt(base/"2026-12-18-systems-reliability/forecast_lock.json",prepared["joint"])
    check_joint(lock)
    field = receipt(path/(site+".json"),prepared["files"][site+".json"])
    labels, p, valid, genes, chrom, info = forecast(base,lock,site)
    require(field["labels"] == labels and prepared["programs"][site]["info"] == info,
            "Changed roster or reliability")
    if study == 670:
        require(assay is None, "Unexpected external reference")
        names, prev, chromosomes, rosters = old.read_packets(base,site)
        require(names == labels[22:] and np.array_equal(prev,p[22:])
                and np.array_equal(chrom,chromosomes), "Different historical assessment")
        keys = ["primary","omit1","omit2","omit3"] if site == "Boston" else ["primary"]
        panels = {k:rosters[k][:2] for k in keys}
        pins = old.ASSAYS
    else:
        require(assay is not None, "No authorized 671 reference pin")
        verified(ROOT/"docs/repeat_systems_karolinska_protein_plan.md", PROTEIN)
        source = base/"2026-12-18-systems-karolinska-protein/score_only"
        ref = receipt(source/"Turku.json",assay)
        require(ref["study"] == 671 and ref["site"] == site == "Turku" and ref["plan"] == PROTEIN
                and ref["assessment"] == TRANSFER and ref["forecast"] == prepared["joint"]
                and ref["rna"] == T_RNA and ref["rna_receipt"] == T_INPUT
                and ref["inventory"] == "a8282e5c9df64b5174fa8bb9c8b0cdd77df27e7490edae487bc6d83248ea4301",
                "Changed 671 reference or study bindings")
        with np.load(verified(source/"Turku.npz",ref["files"]["Turku.npz"])) as f:
            old.validate(f,genes,site)
            panels = paired_panels(f["log2fc"][:,0],f["replicates"],valid)
        pins = {site:assay}
    take = panels["primary"][1]
    require(take.sum() >= 1000 and all(np.array_equal(mask,take) and np.isfinite(y[take]).all()
                                      for y,mask in panels.values()), "Insufficient or inconsistent support")
    return field,p,chrom,panels,prepared,pins


def assess_panel(dest, key, y, p, chrom, names, spec, families, draws=16384):
    """Reuse the 658 arithmetic on its original seed and masks for every fixed pair."""
    sums, counts, metrics, alias = old.points(y, p, chrom, spec)
    files = [dest/(key+".npz"), dest/(key+".csv.gz")]
    with files[0].open("xb") as f:
        np.savez_compressed(f,chromosomes=np.unique(chrom),counts=counts,sums=sums,alias=alias,**metrics)
    mae = metrics["mae"]
    repeats = [draws]
    if key == "primary" and any(mae[0] < mae[families[k]].min() for k in ("field","corrected")):
        repeats.append(65536)
    ties = {}
    for family, ids in families.items():
        minimum = min(mae[ids])
        ties[family] = dict(exact=[names[i] for i in ids if mae[i] == minimum],
                            near=[names[i] for i in ids if 0 < mae[i]-minimum <= 1e-12])
    recorded = []
    keep = set(families) | set(names[1:len(p)])
    with files[1].open("xb") as raw, gzip.GzipFile(
            fileobj=raw,mode="wb",mtime=0,compresslevel=2) as compressed, io.TextIOWrapper(
            compressed,encoding="utf-8",newline="") as stream:
        writer = None
        for n in repeats:
            resources()
            for j,row in enumerate(old.paired(sums,counts,names,families,n,True,chunk=48)):
                if j % 6144 == 0:
                    resources()
                # 658 uses the first forecast but stamps its old nominee name in every row.
                row["model"] = names[0]
                if writer is None:
                    writer = csv.DictWriter(stream,fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                if row["comparison"] in keep:
                    recorded.append(row)
                if row["comparison"] in ("field","corrected","older"):
                    print(key,n,row["comparison"],row["winner"],row["gain_pct"],
                          row["lower_pct_97_5"],row["upper_pct_97_5"],flush=True)
    return dict(n=len(y),nonzero=int(np.count_nonzero(y)),distinct=len(set(alias)),ties=ties,
                draws=repeats,chromosomes=np.unique(chrom).tolist(),counts=counts.tolist(),
                files={f.name:digest(f) for f in files},records=recorded)


def assess(root, pin, site, stage, assay=None):
    field,p,chrom,panels,prepared,pins = assessment_inputs(root,pin,site,assay)
    require(stage in ("primary","omissions"), "Unknown stage")
    out = root/"assessed"/site
    out.mkdir(exist_ok=True,parents=True)
    for key,(target,mask) in panels.items():
        if (key == "primary") != (stage == "primary"):
            continue
        resources()
        report = out/(key+".json")
        if report.exists():
            previous = json.loads(report.read_bytes())
            require(previous["prepared"] == pin and previous["site"] == site
                    and previous["assays"] == pins and previous["panel"] == key,"Invalid restart")
            for name,sha in previous["files"].items():
                verified(out/name,sha)
            continue
        print("Verified",site,key,int(mask.sum()),flush=True)
        # 658 paired expects single to be the second group. Restore order after JSON sorting.
        order = ["field","single","pair","own_pairs","older","old_single","old_pair",
                 "current","cross","corrected","corrected_single","corrected_pair"]
        families = {k:field["groups"][k] for k in order}
        entry = assess_panel(out,key,target[mask],p[:,mask],chrom[mask],field["names"],
                             field["definitions"],families)
        require(code() == prepared["code"], "Changed implementation")
        save(report,dict(study=prepared["study"],site=site,panel=key,seed=655,prepared=pin,
                         joint=prepared["joint"],assays=pins,mask_sha256=sha256(mask).hexdigest(),**entry))
        print(digest(report),flush=True)


if __name__ == "__main__":
    resources()
    home = Path(sys.argv[2]).resolve()
    if sys.argv[1] == "prepare":
        preflight(home,int(sys.argv[3]),sys.argv[4])
    elif sys.argv[1] == "assess":
        assess(home,*sys.argv[3:])
    else:
        raise ValueError("Expected prepare or assess")

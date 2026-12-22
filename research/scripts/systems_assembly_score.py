"""Study 695. Assess only the three previously completed historical programs."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import numpy as np

from scripts import systems_reliability_score as before
from scripts.systems_reliability_score import digest, receipt, require, resources, save, verified
from vhcell.systems_assembly import MODES
from vhcell.systems_field import build_field

PLAN="a1812f84e15459ce184d8abe3fb5f5091fef15272a068d13dffccfde3e2a268b"
ISSUE="ce49eac4af5b763f9db93b5dfe65a7cbfe31d57baea5cffc2755fde4c0270add"
LOCK="f75dd78be83543ebdbfe03f1fafc091bc0152684e95b916bc701d67e021accaf"
EARLIER="fb1590c5c4ef74ff653a20d0d317e017467c17e360f29ad7bd92ddeeb83e3344"
PIN670="61d27aff2200a69084bf1f7c83748e86a068774048fd6352f8a59355298f1624"
PIN672="85dd842de9f01dba5f48722241a0c721ac6e6e4301ab33cb04a30304734beff7"
ASSAY671="b42cc85042bf8ae0f037fac3a55342b512f4893f6f6b960713e42e7d81d15177"
SITES=("Boston","EMBL","Turku")
CODE=(*before.CODE,"src/vhcell/systems_assembly.py","scripts/systems_assembly_score.py",
      "tests/test_systems_assembly_score.py","scripts/systems_assembly_score_verify.py",
      "scripts/systems_renewal_score_verify.py","scripts/systems_renewal_score_report.py",
      "scripts/systems_reliability_score_verify.py","docs/repeat_systems_assembly_test_plan.md")
ORDER=("field","single","pair","own_pairs","older","old_single","old_pair","pre668","added668",
       "current","current_single","cross","corrected")


def protect(scoring):
    def audit(event,args):
        if event=="socket.connect":
            raise PermissionError("Offline only")
        if event!="open" or not isinstance(args[0],(bytes,str)):
            return
        path=os.path.realpath(os.fsdecode(args[0])).lower()
        if ("amsterdam" in path or "bcell" in path or "b-cell" in path or
                path.endswith((".xlsx",".xls",".raw")) or
                (not scoring and ("/score_only/" in path or "/assessed/" in path))):
            raise PermissionError("Outside historical study")
    return audit


def historical(base,site):
    require(site in SITES,"Not an eligible historical program")
    if site=="Turku":
        return base/"2026-12-18-systems-turku-test",PIN672,ASSAY671
    return base/"2026-12-18-systems-reliability-test",PIN670,None


def code():
    return {f:digest(before.ROOT/f) for f in CODE}


def groups(spec):
    require(len(spec)==65417,"Incorrect field")
    parts={name:[] for name in ORDER}
    for k,(i,j,_) in enumerate(spec[1:],1):
        if i==0:
            parts["own_pairs"].append(k)
            continue
        category="single" if i==j else "pair"
        for name in ("field",category,"corrected"):
            parts[name].append(k)
        if i>=16:
            parts["older"].append(k)
            parts["old_"+category].append(k)
            if i>=38:
                parts["pre668"].append(k)
            elif j<38:
                parts["added668"].append(k)
        elif j>=16:
            parts["cross"].append(k)
        else:
            parts["current"].append(k)
            if i==j:
                parts["current_single"].append(k)
    require([len(v) for v in parts.values()]==
            [64792,208,64584,624,55777,193,55584,43776,715,330,15,8685,64792],
            "Unexpected group count")
    return parts


def forecast(base,site):
    previous,pin,_=historical(base,site)
    full=base/"2026-12-18-systems-assembly"
    lock=receipt(full/"forecast_lock.json",LOCK)
    verified(before.ROOT/"docs/repeat_systems_assembly_plan.md",ISSUE)
    registered=receipt(previous/"fields/prepared.json",pin)
    require(registered["joint"]==EARLIER and registered["code"]==before.code(),
            "Older release mismatch")
    joint=receipt(base/"2026-12-18-systems-reliability/forecast_lock.json",EARLIER)
    before.check_joint(joint)
    names,values,valid,genes,chrom,_=before.forecast(base,joint,site)
    labels=list(MODES)+names
    require(lock["study"]==691 and lock["plan"]==ISSUE and lock["method"]=="assembly"
            and lock["methods"]==labels,"Incorrect 691 release")
    pointers=lock["forecasts"][site]
    archive=full/"predict"/site
    record=receipt(archive/"issued.json",pointers["issue"])
    require(record["study"]==691 and record["program"]==site and record["nominee"]==labels[0]
            and record["plan"]==ISSUE and record["methods"]==labels and record["info"]["max_gap"]<.001
            and record["files"]["protein.npz"]==pointers["forecasts"]
            and pointers["response"]==joint["forecasts"][site]["response"]==record["inputs"]["rna"]
            and pointers["rna"]==record["valid"]==int(valid.sum())
            and all(digest(before.ROOT/k)==v for k,v in record["code"].items()),"Bad forecast")
    with np.load(verified(archive/"protein.npz",pointers["forecasts"])) as f:
        p=f["predictions"]
        require(f["names"].tolist()==labels and f["minutes"].tolist()==[1440]
                and np.array_equal(f["genes"],genes) and np.array_equal(f["valid"],valid)
                and p.shape==(209,19301) and np.isfinite(p).all() and not p[:,~valid].any()
                and np.array_equal(p[16:],values),"Changed estimate, support or axis")
    return labels,p,chrom,pointers


def prepare(root):
    verified(root/"plan.md",PLAN)
    verified(before.ROOT/"docs/repeat_systems_assembly_test_plan.md",PLAN)
    stamps=code()
    folder=root/"fields"
    folder.mkdir()
    programs={}
    for site in SITES:
        resources()
        labels,_,_,pointers=forecast(root.parent,site)
        programs[site]=pointers
        if site==SITES[0]:
            names,spec=build_field(labels)
            parts=groups(spec)
            roster=dict(labels=labels,names=names,definitions=spec,groups=parts)
            save(folder/"roster.json",roster)
        require(labels==roster["labels"],"Inconsistent labels")
    require(code()==stamps,"Changed sources")
    save(folder/"prepared.json",dict(study=695,plan=PLAN,lock=LOCK,earlier=EARLIER,
         programs=programs,code=stamps,roster=digest(folder/"roster.json"),
         counts={name:len(ids) for name,ids in parts.items()}))
    print(digest(folder/"prepared.json"),flush=True)


def inputs(root,pin,site):
    previous,stamp,assay=historical(root.parent,site)
    doc=receipt(root/"fields/prepared.json",pin)
    verified(root/"plan.md",PLAN)
    require(doc["plan"]==PLAN and doc["lock"]==LOCK and doc["code"]==code()
            and set(doc["programs"])==set(SITES),"Unsealed work")
    field=receipt(root/"fields/roster.json",doc["roster"])
    labels,p,chrom,pointers=forecast(root.parent,site)
    require(labels==field["labels"] and doc["programs"][site]==pointers,"Altered field")
    # Only after the prediction checks, use the unchanged 670/672 readers.
    old,old_p,axis,panels,_,pins=before.assessment_inputs(previous,stamp,site,assay)
    require(labels[16:]==old["labels"] and np.array_equal(p[16:],old_p)
            and np.array_equal(axis,chrom),"Differing assessment")
    return field,p,chrom,panels,pins


def assess(root,pin,site,stage):
    require(stage in ("primary","omissions"),"Wrong step")
    field,p,chrom,panels,pins=inputs(root,pin,site)
    folder=root/"assessed"/site
    folder.mkdir(exist_ok=True,parents=True)
    parts={k:field["groups"][k] for k in ORDER}
    for key,(target,mask) in panels.items():
        if (key=="primary")!=(stage=="primary"):
            continue
        report=folder/(key+".json")
        if report.exists():
            record=json.loads(report.read_bytes())
            require(record["prepared"]==pin and record["assays"]==pins and
                    record["site"]==site and record["panel"]==key,"Stale result")
            for name,expected in record["files"].items():
                verified(folder/name,expected)
            continue
        resources()
        print(site,key,int(mask.sum()),flush=True)
        record=before.assess_panel(folder,key,target[mask],p[:,mask],chrom[mask],
                                   field["names"],field["definitions"],parts)
        require(code()==receipt(root/"fields/prepared.json",pin)["code"],"Changed source")
        save(report,dict(study=695,site=site,panel=key,seed=655,prepared=pin,
                         joint=LOCK,assays=pins,mask_sha256=sha256(mask).hexdigest(),**record))
        print(digest(report),flush=True)


if __name__=="__main__":
    command=sys.argv[1]
    require(command in ("prepare","assess"),"Unregistered stage")
    sys.addaudithook(protect(command=="assess"))
    resources()
    home=Path(sys.argv[2]).resolve()
    if command=="prepare":
        prepare(home)
    else:
        assess(home,*sys.argv[3:])

"""Study 861. Historical observations on the original outer chromosome groups only."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

from vhcell.systems_field import build_field, losses
from vhcell.systems_source_field import compare


REPO = Path(__file__).resolve().parents[1]
PLAN = "1992a1547d4f9226fda9479fcde8db3b9761923db7cd8100e95ae6a6a2416da5"
PROGRAM = "67dc13ebbd463c1be467b4997ea09e4e845d06c52a9abe79bba07a7031abe639"
AXIS = "28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264"
SERIES = ("GSE33538", "GSE53405", "GSE14987")
PANELS = {**{s: [i] for i,s in enumerate(SERIES)}, "Weizmann": [0,1]}
DRAWS = (16384, 65536)
METHODS = ("rank linear conventional without_transport statistical transport midpoint direct no_history "
           "no_line flat ridge boost kernel mean median zero").split()
LABELS = ["860."+s for s in METHODS]
NOMINEE, STANDALONE = "860.rank", "860.transport"


def require(ok, what):
    if not ok:
        raise ValueError(what)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stamp():
    paths = ("scripts/systems_egf_rank_test.py", "scripts/systems_egf_rank_test_replay.py",
             "tests/test_systems_egf_rank_test.py", "src/vhcell/systems_source_field.py",
             "src/vhcell/systems_comparison.py", "src/vhcell/systems_field.py")
    return {key: digest(REPO/key) for key in paths}


def field():
    names,spec = build_field(LABELS)
    a,b = np.array([s[:2] for s in spec]).T
    controls = np.isin(METHODS, ["statistical","conventional",*METHODS[-7:]])
    eligible = (a!=0)&(b!=0)
    return names,spec,dict(field=np.flatnonzero(eligible),
        own_pairs=np.flatnonzero(~eligible & (a!=b)), unrestricted=np.arange(1,len(names)),
        single=np.arange(1,len(LABELS)), controls=np.flatnonzero(controls[a]&controls[b]))


def verify_join(p,fold,parts):
    require(len(parts)==4 and p.shape==(17,len(fold),3) and set(fold)==set(range(4)), "Missing fold")
    for k,(ids,values) in enumerate(parts):
        require(np.array_equal(ids,np.flatnonzero(fold==k)) and np.array_equal(values,p[:,ids]),
                "Forecast join disagrees")


def inputs(root, pin):
    from scripts import systems_egf_rank as issue
    from scripts.systems_polymerase_controls import folds
    folder = root/"2026-12-19-systems-egf-rank"
    joint = folder/"issued"
    require(digest(folder/"program.sha256")==PROGRAM and digest(joint/"issued.json")==pin,
            "Unregistered forecasts")
    note = json.loads((joint/"issued.json").read_bytes())
    code = issue.stamp()
    require(note["study"]==860 and note["key"]=="join" and note["plan"]==issue.PLAN
            and note["code"]==code and note["context"]==issue.CONTEXT and note["rank"]==issue.RANK
            and note["sources"]==issue.programs.earlier.SOURCE and note["names"]==METHODS
            and note["nominee"]=="rank" and sorted(note["inputs"])==list("0123")
            and digest(joint/"predictions.npz")==note["files"]["predictions.npz"], "Bad forecast stamp")
    with np.load(joint/"predictions.npz",allow_pickle=False) as f:
        p,chrom,fold = f["pred"],f["chromosome"],f["fold"]
        require(f["series"].tolist()==list(SERIES) and f["names"].tolist()==METHODS and
                np.array_equal(f["ids"],np.arange(19301)) and np.array_equal(folds(chrom),fold)
                and np.isfinite(p).all() and (np.abs(p)<=1).all() and not p[-1].any(), "Prediction axis")
        genes = f["genes"]
    atlas = root/"2026-12-18-systems-atlas/issued/metadata.npz"
    require(digest(atlas)==AXIS,"Coding atlas digest")
    with np.load(atlas,allow_pickle=False) as f:
        require(np.array_equal(f["genes"],genes) and np.array_equal(f["chromosome"],chrom),"Changed atlas")
    pairs,parts = {},[]
    for key in "0123":
        receipt = json.loads((folder/("fold"+key)/"issued.json").read_bytes())
        require(sorted(receipt["inputs"])==sorted(issue.parents(int(key))),"Inner lineage")
        for pair,value in receipt["inputs"].items():
            require(pairs.setdefault(pair,value)==value,"Changed inner receipt")
        part = issue.restore(folder,key,note["inputs"][key],code)
        parts.append((part["ids"],part["pred"]))
        for k,axis in [("genes",genes),("chromosome",chrom),("fold",fold)]:
            require(np.array_equal(part[k],axis),"Wrong outer axes")
    verify_join(p,fold,parts)
    require(set(pairs)==set(issue.PAIRS),"Missing inner receipt")
    for key,value in pairs.items():
        part = issue.restore(folder,key,value,code)
        require(np.array_equal(part["fold"],fold) and np.array_equal(part["genes"],genes) and
                np.array_equal(part["chromosome"],chrom),"Changed inner axis")
    source = root/"2026-12-19-systems-egf-rank-folds/issued"
    require(digest(source/"issued.json")==issue.RANK,"Different study 858")
    prior = json.loads((source/"issued.json").read_bytes())
    y = np.full((len(genes),3),np.nan)
    for j,series in enumerate(SERIES):
        for k in range(4):
            path = f"{series}/fold{k}.npz"
            packet = source/"truth"/path
            require(digest(packet)==prior["truth"][path],"Truth pin")
            with np.load(packet,allow_pickle=False) as f:
                ids,target = f["test"],f["y"]
                require(np.all(fold[ids]==k) and np.all(np.diff(ids)>0) and target.shape==ids.shape
                        and np.isfinite(target).all() and (np.abs(target)<=1).all(),"Truth partition")
                y[ids,j] = target
        require(np.isfinite(y[:,j]).sum()==prior["panels"][series]["genes"],"Missing targets")
    return y,p,chrom,issue.RANK


def totals(y,p,chrom,cols,spec):
    roster = sorted(set(chrom[np.isfinite(y[:,cols]).any(1)].tolist()))
    parts = [losses(y[:,[j]],p[:,:,[j]],chrom,roster,spec) for j in cols]
    return np.stack([t[0] for t in parts]),np.stack([t[1] for t in parts]),roster


def points(v,n):
    return (v.sum(1)/n.sum(1)[:,None]).mean(0)


def ranking(names,point,zero):
    order = np.argsort(point,kind="stable").argsort()+1
    base = float(point[names.index(zero)])
    return [dict(name=name,rank=int(order[i]),mae=float(e),gain_vs_zero=base-float(e),
                 gain_vs_zero_pct=100*(base-float(e))/base if base else None) for i,(name,e) in enumerate(zip(names,point))]


def contrasts(v,n,names,groups,draws):
    k = len(LABELS)
    rows = compare(v,n,names,k,{NOMINEE: groups,STANDALONE: {}},draws,637,chunk=32)
    return rows[NOMINEE]+[r for r in rows[STANDALONE] if r["comparison"] in LABELS]


def decisions(panels):
    sets = []
    for key in PANELS:
        require(set(panels[key]["runs"])==set(map(str,DRAWS)),"Missing run")
        for rows in panels[key]["runs"].values():
            sets.append((key,{r["model"]+"/"+r["comparison"]:r for r in rows}))
    def passes(key,r):
        if key in SERIES[:2]:
            return r["upper_97_5"]>=0
        return r["gain"]>0 and r["lower_97_5"]>0 and min(r["omissions"])>0
    return {label:all(passes(key,rows[label]) for key,rows in sets)
            for label in sorted(set.intersection(*(set(rows) for _,rows in sets)))}


def save_table(path,rows):
    with path.open("x") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return digest(path)


def metrics(y,p,series):
    valid = np.isfinite(y)
    target = y[valid]
    for name,pred in zip(LABELS,p[:,valid],strict=True):
        error = pred-target
        sign = np.sign(pred)*np.sign(target)
        yield dict(series=series,model=name,observations=len(target),mae=np.abs(error).mean(),
                   bias=error.mean(),mse=np.mean(error**2),matched_sign=(sign>0).sum(),opposite=(sign<0).sum(),
                   ties=(sign==0).sum(),correlation=np.corrcoef(pred,target)[0,1] if pred.std() and target.std() else None)


def assess(dest,pin):
    require(digest(REPO/"docs/repeat_systems_egf_rank_test_plan.md")==PLAN,"Plan changed")
    code = stamp()
    y,p,chrom,rank = inputs(dest.parent,pin)
    out = dest/"scores"
    out.mkdir()
    names,spec,groups = field()
    report = dict(study=861,plan=PLAN,code=code,issued=pin,prior=rank,names=names,panels={},
                  groups={k:v.tolist() for k,v in groups.items()})
    table, summary = [],[]
    for endpoint,cols in PANELS.items():
        v,n,roster = totals(y,p,chrom,cols,spec)
        path = out/(endpoint+".npz")
        np.savez_compressed(path,values=v,counts=n,chromosome=roster,series=[SERIES[j] for j in cols])
        scores = ranking(names,points(v,n),"860.zero")
        table.extend(dict(endpoint=endpoint,**r) for r in scores)
        panel = dict(series=[SERIES[j] for j in cols],observations=n.sum(1).tolist(),chromosomes=roster,
                     totals=digest(path),scores=scores,runs={})
        for draws in DRAWS:
            rows = contrasts(v,n,names,groups,draws)
            panel["runs"][str(draws)] = rows
            for row in rows:
                flat = dict(endpoint=endpoint,**row)
                omissions = flat.pop("omissions")
                summary.append(dict(**flat,omission_min=min(omissions),omission_positive=sum(x>0 for x in omissions)))
        report["panels"][endpoint] = panel
    report["decisions"] = decisions(report["panels"])
    report["metrics"] = save_table(out/"metrics.csv",[r for i,s in enumerate(SERIES) for r in metrics(y[:,i],p[:,:,i],s)])
    report["points"] = save_table(out/"points.csv",table)
    report["summary"] = save_table(out/"summary.csv",summary)
    require(stamp()==code,"Scoring code changed")
    path=out/"comparisons.json.gz"
    with path.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(report,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print("Saved",digest(path),flush=True)


if __name__=="__main__":
    assess(Path(sys.argv[1]),sys.argv[2])

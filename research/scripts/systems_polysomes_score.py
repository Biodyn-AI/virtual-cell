"""Study 689. Score each fixed method and reselect group winners in paired draws."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.systems_polysomes_reference import FIELD, ISSUE, PLAN, digest, verify
from vhcell.systems_field import build_field, losses, _summaries


def deletions(levels, ids):
    """Omit one array after fixed common normalization on the primary panel."""
    changes = {}
    for arm in [0,1]:
        for minute in [0,1]:
            for replicate in range(3):
                updated = levels.mean(axis=2)
                updated[arm,minute] = np.delete(levels[arm,minute], replicate, axis=0).mean(0)
                changes["drop_"+ids[arm,minute,replicate]] = (
                    updated[1,1]-updated[1,0] - (updated[0,1]-updated[0,0]))
    return changes


def groups(labels, spec, curves):
    out = {k:[] for k in ("singles","pairs","field","distinct","own_pairs",
                           "constants","measurements","learners")}
    const = {i for i,name in enumerate(labels) if name=="zero" or name.startswith(("plus","minus"))}
    measured = {i for i,name in enumerate(labels) if name.startswith(
        ("rna_", "footprint_", "te_", "author_te_", "center_", "interpolate_", "mean_",
         "strict_te", "clipped_linear"))} | const
    learners = {i for i,name in enumerate(labels) if name.startswith(("trees","ridge"))}
    seen = set()
    for k,(i,j,w) in enumerate(spec):
        if i==0 and j!=0:
            out["own_pairs"].append(k)
            continue
        vector = w*curves[i]+(1-w)*curves[j]
        vector[vector==0.] = 0.  # Normalize both representations of exact zero before hashing.
        key = hashlib.sha256(np.ascontiguousarray(vector)).digest()
        if i==0:
            seen.add(key)
            continue
        out["field"].append(k)
        out["singles" if i==j else "pairs"].append(k)
        if key not in seen:
            out["distinct"].append(k)
            seen.add(key)
        for family, members in [("constants",const),("measurements",measured),("learners",learners)]:
            if i in members and j in members:
                out[family].append(k)
    return {k:v for k,v in out.items() if v}


def summaries(sums, counts, names, group_ids, draws, chunk=128):
    """Bootstrap on chromosome sums. Retain all unmodified fixed-pair comparisons."""
    width=len(counts)
    choice=np.random.default_rng(689).integers(width,size=(draws,width))
    weights=np.zeros((1+width+draws,width))
    weights[0]=1.
    weights[1:1+width]=1.-np.eye(width)
    np.add.at(weights[-draws:],(np.arange(draws)[:,None],choice),1.)
    denom=weights@counts
    if width<2 or np.min(denom)<=0 or not np.isfinite(sums).all():
        raise ValueError("Invalid chromosome roster")
    chosen=(weights@sums[:,0])/denom
    membership=np.zeros((len(names),len(group_ids)),bool)
    best=np.full((len(weights),len(group_ids)),np.inf)
    for k,indices in enumerate(group_ids.values()):
        membership[indices,k]=True
    for start in range(1,len(names),chunk):
        stop=min(start+chunk,len(names))
        labels=names[start:stop]
        scores=np.asfortranarray((weights@sums[:,start:stop])/denom[:,None])
        yield from _summaries(labels,chosen,scores,labels,[1]*len(labels),width,draws,"occupancy")
        for k, part in enumerate(membership[start:stop].T):
            if part.any():
                # Collapse the entire block only when every label belongs to this family.
                local = scores if part.all() else scores[:,part]
                np.minimum(best[:,k],local.min(axis=1),out=best[:,k])
    points=sums.sum(0)/counts.sum()
    winners=[names[indices[np.argmin(points[indices])]] for indices in group_ids.values()]
    yield from _summaries(list(group_ids),chosen,best,winners,[len(x) for x in group_ids.values()],
                          width,draws,"occupancy")


def diagnostics(pred, y):
    residual = pred-y
    nz = y!=0
    valid = np.any(nz)
    summary = []
    for p,r in zip(pred,residual,strict=True):
        summary.append(dict(bias=float(np.mean(r)),mae=float(np.abs(r).mean()),
                            sign=float(np.mean(.5+.5*np.sign(p[nz])*np.sign(y[nz]))) if valid else None,
                            correlation=float(np.corrcoef(p,y)[0,1]) if np.ptp(p) and np.ptp(y) else None))
    return summary


def score_panel(output, key, reference, y, mask, labels, curves, names, spec):
    mask = mask & np.isfinite(y)
    if not mask.any():
        return dict(panel=key, genes=0, status="empty")
    actual=y[mask]
    panel=curves[:,mask]
    chromosomes=reference["chromosome"][mask]
    ordered=sorted(set(chromosomes))
    totals,counts=losses(actual[:,None],panel[:,:,None],chromosomes,ordered,spec)
    points=totals.sum(0)/counts.sum()
    groups_by_name = groups(labels,spec,panel)
    selected=np.array([ids[np.argmin(points[ids])] for ids in groups_by_name.values()])
    if len(ordered)>1:
        omitted=(totals.sum(0)-totals)/(counts.sum()-counts[:,None])
        best=np.stack([np.asarray(ids)[omitted[:,ids].argmin(1)] for ids in groups_by_name.values()],axis=1)
    else:
        omitted=np.empty((0,len(names)))
        best=np.empty((0,len(groups_by_name)),int)
    with (output/(key+".npz")).open("xb") as f:
        np.savez_compressed(f,mask=mask,chromosomes=np.array(ordered),counts=counts,sums=totals,
                            points=points,gains=points-points[0],omissions=omitted,
                            omission_gain=omitted-omitted[:,:1],winner_indices=selected,
                            omission_indices=best)
    field = selected[list(groups_by_name).index("field")]
    repeat = points[field]>points[0]
    schedules = ([16384,65536] if repeat else [16384]) if len(ordered)>1 else []
    # Write fixed comparisons incrementally to bound memory, including at the higher draw count.
    report=dict(panel=key,genes=len(actual),chromosomes=len(ordered),distinct=len(groups_by_name.get("distinct",[])),
                nominee_loss=float(points[0]),winner=names[field],gain=float(points[field]-points[0]),
                schedules=schedules,selected=[])
    info=dict(panel=key,group_order=list(groups_by_name),groups=groups_by_name,
              single_diagnostics=diagnostics(panel,actual))
    keep=set(groups_by_name)|{"zero","direct","shuffle_loading","shuffle_response"}
    with gzip.open(output/(key+".json.gz"),"xt",encoding="utf-8",compresslevel=2) as stream:
        stream.write(json.dumps(info,allow_nan=False)[:-1]+',"summaries":[')
        first=True
        for draws in schedules:
            for row in summaries(totals,counts,names,groups_by_name,draws):
                if not first:
                    stream.write(",")
                first=False
                stream.write(json.dumps(row,allow_nan=False,separators=(",",":")))
                if row["comparison"] in keep:
                    report["selected"].append(row)
        stream.write("]}\n")
    return report


def load_inputs(folder, ref_sha):
    forecast = verify(folder)
    reference = folder/"score_only"
    receipt=reference/"reference.json"
    if digest(receipt)!=ref_sha:
        raise ValueError("Reference receipt mismatch")
    meta=json.loads(receipt.read_text())
    if (meta["plan"]!=PLAN or meta["issue"]!=ISSUE or meta["field"]!=FIELD
            or digest(reference/"reference.npz")!=meta["files"]["reference.npz"]):
        raise ValueError("Reference or scope mismatch")
    with np.load(reference/"reference.npz") as f:
        observed=dict(f)
    with np.load(forecast/"forecast.npz") as p:
        np.testing.assert_equal(p["genes"],observed["genes"])
        np.testing.assert_equal(p["minutes"],[40])
        labels=p["names"].tolist()
        curves=p["predictions"][:,:,0]
    if (labels!=json.loads((forecast/"issued.json").read_text())["names"] or labels[0]!="occupancy"
            or curves.shape!=(91,19301) or not np.isfinite(curves).all()):
        raise ValueError("Changed forecasts")
    return observed,labels,curves


def assess(folder, ref_sha):
    ref,labels,curves=load_inputs(folder,ref_sha)
    names,spec=build_field(labels)
    if len(names)!=12376:
        raise ValueError("Unexpected competitor count")
    complete=ref["complete"]
    panels={"primary":(ref["y"],complete),"supported":(ref["y"],complete&ref["support"]),
            "source_complete":(ref["y"],complete&ref["source_complete"]),
            "unsupported":(ref["y"],complete&~ref["support"]),
            "subpolysomal":(ref["y_sub"],np.isfinite(ref["y_sub"]))}
    for key, change in deletions(ref["levels"],ref["run_ids"]).items():
        panels[key]=(change,complete)
    output=folder/"scored"
    field=dict(names=names,spec=spec,seed=689,primary="occupancy",panels=list(panels),
               reference=ref_sha,issue=ISSUE,plan=PLAN,code=digest(Path(__file__)))
    with (output/"field.json").open("x") as f:
        json.dump(field,f,sort_keys=True)
    records = []
    for key,(values,mask) in panels.items():
        report=score_panel(output,key,ref,values,mask,labels,curves,names,spec)
        records.append(report)
        with (output/(key+"_summary.json")).open("x") as f:
            json.dump(report,f,allow_nan=False)
        print(key,report["genes"],report.get("winner"),report.get("gain"),flush=True)
    full=next(r for r in records[0]["selected"] if r["comparison"]=="field" and r["draws"]==16384)
    required=[r for r in records[0]["selected"] if r["comparison"]=="field"]
    accepted=bool(full["gain"]>0 and all(r["lower_97_5"]>0 for r in required)
                  and min(full["omissions"])>0 and all(r["gain"]>0 for r in records[5:]))
    with (folder/"scored.json").open("x") as f:
        json.dump(dict(plan=PLAN,reference=ref_sha,issue=ISSUE,decision=accepted,
                       files={p.name:digest(p) for p in sorted(output.iterdir()) if not p.name.startswith(".")}),
                  f,sort_keys=True,indent=2)
        f.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("reference_sha")
    args=parser.parse_args()
    assess(args.folder,args.reference_sha)

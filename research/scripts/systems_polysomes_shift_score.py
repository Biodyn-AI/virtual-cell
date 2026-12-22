"""Study 696. Evaluate chromosome-held predictions separately under each baseline convention."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import systems_polysomes_shift as study
from scripts.systems_polysomes_reference import digest
from scripts.systems_polysomes_score import summaries
from vhcell.systems_field import build_field


def competitors(spec,n_new):
    groups = {name:[] for name in ("field","historical","singles","pairs","own_pairs")}
    for k,(i,j,_) in enumerate(spec):
        if i==0:
            if j:
                groups["own_pairs"].append(k)
            continue
        groups["field"].append(k)
        groups["singles" if i==j else "pairs"].append(k)
        if min(i,j)>=n_new:
            groups["historical"].append(k)
    return groups


def weights(width,draws=16384):
    indices = np.random.default_rng(689).integers(width,size=(draws,width))
    basis = np.eye(width,dtype=int)
    return np.vstack((np.ones(width),1-basis,basis[indices].sum(1)))


def intervals(values,width):
    bounds = np.quantile(values[width+1:],[.0125,.025,.975,.9875])
    return dict(point=values[0],omissions=values[1:width+1].tolist(),
                lower_97_5=bounds[0],lower_95=bounds[1],upper_95=bounds[2],upper_97_5=bounds[3])


def strata(arms,chromosome,cell,supported):
    """Sufficient statistics for support contrasts standardized on overlapping cells."""
    code = np.unique(chromosome,return_inverse=True)[1]
    grouped = np.zeros((code.max()+1,30,2,3))
    np.add.at(grouped,(code[:,None],cell,supported[:,None].astype(int)),
              np.concatenate((np.ones((*arms.shape[:2],1)),arms),axis=2))
    return grouped


def correlation(x,y,chromosome,w):
    m = np.stack((np.ones_like(x),x,y,x*x,y*y,x*y),axis=2)
    grouped = np.stack([m[chromosome==c].sum(axis=(0,1)) for c in np.unique(chromosome)])
    n,sx,sy,sxx,syy,sxy = (w@grouped).T
    return (n*sxy-sx*sy)/np.sqrt((n*sxx-sx*sx)*(n*syy-sy*sy))


def describe(folder,label,shared,x,changes,w):
    chromosome = shared["chromosome"]
    width = len(np.unique(chromosome))
    support = shared["bio"][:,:2].sum(1).astype(int)
    decile = np.searchsorted(np.quantile(x[:,:,0],np.arange(.1,1,.1)),x[:,:,0])+1
    probes = np.minimum(shared["count"],3)
    cells = (decile-1)*3 + (probes-1)[:,None]
    table = strata(changes,chromosome,cells,support>0)
    raw,balanced = study.support_gap(table,w)
    shared_cells = table.sum(0)[:,:,0]
    shared_count = shared_cells[(shared_cells>0).all(1)].sum(0)
    gap_corr = correlation(x[:,:,2],changes[:,:,1]-changes[:,:,0],chromosome,w)
    stats = dict(gap_correlation=intervals(gap_corr,width),
                 overlap_gene_splits=shared_count.astype(int).tolist(),
                 all_gene_splits=shared_cells.sum(0).astype(int).tolist())
    for name,r in (("raw",raw),("standardized",balanced)):
        stats[name] = {key:intervals(col,width) for key,col in zip(("total","poly","contrast"),r.T)}

    # Count gene-splits. These repeat a gene up to nine times and are never bootstrap units.
    splits = {"all":np.ones_like(decile,dtype=bool)}
    for k in range(1,11):
        splits[f"total_{k}"] = decile==k
    for name,v in (("mapped",probes),("retained",np.minimum(shared["retained"],3))):
        for k in (1,2,3):
            splits[f"{name}_{k}"] = np.broadcast_to(v[:,None]==k,decile.shape)
    with (folder/(label+"_profiles.csv")).open("x") as stream:
        writer=csv.writer(stream)
        writer.writerow(["stratum","source","genes","gene_splits","raw_total","raw_poly",
                         "baseline_total","baseline_poly","delta_total","delta_poly","contrast"])
        for group,take in splits.items():
            for kind,idx in (("all",support>=0),("none",support==0),("partial",support==1),
                             ("complete",support==2),("any",support>0)):
                m = take & idx[:,None]
                if not m.any():
                    continue
                total,poly = changes[m].mean(0)
                bases = np.average(shared["baseline"],axis=0,weights=m.sum(1))
                writer.writerow([group,kind,int(m.any(1).sum()),int(m.sum()),
                                 *x[m,:2].mean(0),*bases,total,poly,poly-total])
    return stats,gap_corr


def evaluate(folder,label,shared,w):
    with np.load(folder/(label+".npz")) as f:
        np.testing.assert_equal(f["genes"],shared["genes"])
        fitted = f["predictions"]
        labels = list(f["names"].tolist())
    n_new = len(labels)
    historical = np.broadcast_to(shared["prior"][:,:,None],(91,*fitted.shape[1:]))
    labels += shared["labels"].tolist()
    names,spec = build_field(labels)
    groups = competitors(spec,n_new)
    if len(groups["historical"])!=12376 or n_new!=12 or labels[0]!="joint":
        raise ValueError("Incomplete comparison roster")
    x,changes = study.rotations(shared["log"],shared["detected"],shared["count"],shared["levels"],
                               coupled=label=="coupled")
    observed = changes[:,:,1]-changes[:,:,0]
    stats,corr = describe(folder,label,shared,x,changes,w)
    chromosome=shared["chromosome"]
    order=sorted(set(chromosome))
    sums,counts,splits=study.losses(observed,np.concatenate((fitted,historical)),chromosome,order,spec)
    field = dict(names=names,spec=spec,groups=groups,seed=689,draws=16384)
    if label=="disjoint":
        with (folder/"field.json").open("x") as f:
            json.dump(field,f)
    elif json.loads((folder/"field.json").read_text())!=json.loads(json.dumps(field)):
        raise ValueError("Inconsistent fields")
    points = sums.sum(0)/counts.sum()
    omitted = (sums.sum(0)-sums)/(counts.sum()-counts[:,None])
    np.testing.assert_allclose(splits.mean(0),points,rtol=0,atol=2e-13)
    np.testing.assert_allclose(points[0],np.abs(observed-fitted[0]).mean(),rtol=0,atol=2e-13)
    with (folder/(label+"_losses.npz")).open("xb") as f:
        np.savez_compressed(f,chromosome=np.array(order),sums=sums,counts=counts,points=points,
                            omissions=omitted,split_points=splits)
    comparisons = {}
    keep = set(groups)|set(labels[:n_new])|{"occupancy","zero","75%:plus5+center_author_te_100"}
    with gzip.open(folder/(label+"_comparisons.jsonl.gz"),"xt",compresslevel=2) as stream:
        for record in summaries(sums,counts,names,groups,16384):
            record["model"]="joint"
            stream.write(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n")
            if record["comparison"] in keep:
                comparisons[record["comparison"]] = record
    for key,ids in groups.items():
        row = comparisons[key]
        np.testing.assert_allclose(row["omissions"],omitted[:,ids].min(1)-omitted[:,0],
                                   rtol=0,atol=2e-13)
    # Construct paired changes in advantage on exactly the same bootstrap draws.
    error = (w@sums[:,:n_new+2])/(w@counts)[:,None]
    extra = {key:error[:,n_new+1]-error[:,j] for j,key in enumerate(labels[:n_new])}
    extra["joint_over_assay"] = error[:,labels.index("assay")]-error[:,0]
    extra["gap_correlation"] = corr
    return dict(shift=stats,comparisons=comparisons),extra


def score(folder,pin):
    if digest(folder/"fitted.json")!=pin or digest(folder/"plan.md")!=study.PLAN:
        raise ValueError("Changed registration or fits")
    fitted = json.loads((folder/"fitted.json").read_text())
    if (fitted["code"]!=digest(Path(study.__file__)) or fitted["plan"]!=study.PLAN or
            any(digest(folder/name)!=value for name,value in fitted["files"].items())):
        raise ValueError("Unauthenticated forecasts")
    shared = study.inputs(folder)
    width = len(np.unique(shared["chromosome"]))
    w = weights(width)
    disjoint,first = evaluate(folder,"disjoint",shared,w)
    print("disjoint verified",flush=True)
    coupled,second = evaluate(folder,"coupled",shared,w)
    print("coupled verified",flush=True)
    difference = {name:intervals(second[name]-first[name],width) for name in first}

    def passed(group):
        row = disjoint["comparisons"][group]
        return bool(row["gain"]>0 and row["lower_97_5"]>0 and min(row["omissions"])>0)

    record = dict(study=696,plan=study.PLAN,reference=study.REFERENCE,fits=pin,genes=len(shared["genes"]),
                  assessment=digest(Path(__file__)),field=digest(folder/"field.json"),disjoint=disjoint,
                  coupled=coupled,coupled_minus_disjoint=difference,
                  incremental=passed("assay_support") and passed("shuffled"),full=passed("field"))
    with (folder/"assessment.json").open("x") as f:
        json.dump(record,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("pin")
    args=parser.parse_args()
    score(args.folder,args.pin)

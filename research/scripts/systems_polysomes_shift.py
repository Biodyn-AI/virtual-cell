"""Study 696. Does assay composition explain the external polysome shift?"""
import argparse
import csv
import gzip
from io import TextIOWrapper
import json
from pathlib import Path
import tarfile

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts import systems_polysomes_reference as geo
from scripts.systems_polysomes_score import load_inputs
from vhcell.systems_field import losses as arm_losses


PLAN="7f4593628ad8f196ccb77f854911264c09cf3ac90ceb99452c41bcf5853379c3"
REFERENCE="8306f2875d1e5aaf368a2c727721b316fb6ed3223c3da571f23670a0a30c8189"
SCORES="705fd080da6d2b85cbb34822041f8566468599e8081c607ac97d435a20735bbd"


def pretreatment(archive,run_ids,mapping,n):
    """Only before-exposure arrays. Do not select probes using any detection flag."""
    values,roster = [],None
    with tarfile.open(archive, "r:") as raw:
        for run in run_ids[:2,0].flat:
            with raw.extractfile(f"{run}.txt.gz") as entry:
                with TextIOWrapper(gzip.GzipFile(fileobj=entry),encoding="latin1") as source:
                    seen = geo.features(source)
            if roster is None:
                roster = sorted(seen)
            if sorted(seen)!=roster:
                raise ValueError("Different pretreatment physical features")
            signal,detection = np.array([seen[key] for key in roster],float).T
            if np.min(signal)<=0 or not np.isfinite(signal).all():
                raise ValueError("Invalid baseline signal")
            log = np.log2(signal)
            values.extend((log-np.median(log),detection))
    gene,counts = geo.aggregate(np.array(values),np.array([p for _,p in roster]),mapping,n)
    log,detected = gene.reshape(2,3,2,n).transpose(2,0,1,3)
    return log,detected,counts


def rotations(log,detected,counts,levels,*,coupled):
    """Return each feature set and each outcome separately to average losses over rotations."""
    rotations,changes = [],[]
    for k in range(9):
        excluded = divmod(k,3)
        idx = [(a+int(coupled))%3 for a in excluded]
        total,poly = log[[0,1],idx]
        hit_t,hit_p = detected[[0,1],idx]
        rotations.append([total,poly,total-poly,hit_t,hit_p,np.log2(counts)])
        changes.append([levels[j,1].mean(0)-np.delete(levels[j,0],a,axis=0).mean(0)
                        for j,a in enumerate(excluded)])
    return np.array(rotations).transpose(2,0,1),np.array(changes).transpose(2,0,1)


def shuffle(bio,chromosome):
    rng = np.random.default_rng(696)
    permuted = bio.copy()
    for c in np.unique(chromosome):
        for group in range(3):
            idx = np.flatnonzero((chromosome==c)&(bio[:,:2].sum(1)==group))
            permuted[idx] = bio[rng.permutation(idx)]
    return permuted


def fold(assay,bio,shuffled,y,train):
    """Fit on an entire set of training chromosomes. Exclude every held response."""
    shape = assay.shape[:2]
    n = shape[1]
    labels = y[train].ravel()
    train_rows = np.repeat(train,n)
    obs = assay.reshape(-1,assay.shape[-1])
    source = np.repeat(bio,n,axis=0)
    joint = np.column_stack((obs,source))

    def estimate(features,linear=False):
        if linear:
            model = make_pipeline(StandardScaler(),Ridge(alpha=256.))
        else:
            model = HistGradientBoostingRegressor(loss="absolute_error",max_iter=40,learning_rate=.1,
                max_leaf_nodes=12,max_bins=64,min_samples_leaf=512,l2_regularization=1.,
                early_stopping=False,random_state=696)
        model.fit(features[train_rows],labels)
        return model.predict(features[~train_rows]).reshape(-1,n)

    fitted = {"joint":estimate(joint),"assay":estimate(obs),
              "assay_support":estimate(np.column_stack((obs,source[:,:2]))),
              "source":estimate(source),
              "shuffled":estimate(np.column_stack((obs,np.repeat(shuffled,n,axis=0)))),
              "ridge_assay":estimate(obs,True),"ridge_joint":estimate(joint,True)}
    base = np.median(labels)
    fitted["median"] = np.full((int((~train).sum()),n),base)
    dx = assay[~train,:,2]-np.median(assay[train,:,2])
    for gain in (25,50,100):
        fitted["rtm"+str(gain)] = base + gain/100.*dx
    support = bio[:,:2].sum(1)
    fallback = fitted["median"].copy()
    for level in range(3):
        use = train & (support==level)
        if use.any():
            fallback[support[~train]==level] = np.median(y[use])
    fitted["support_median"] = fallback
    return fitted


def crossfit(assay,bio,y,chromosome,label):
    ordered = sorted(set(chromosome))
    scrambled = shuffle(bio,chromosome)
    estimates = {}
    for c in ordered:
        train = chromosome!=c
        fitted = fold(assay,bio,scrambled,y,train)
        if not estimates:
            estimates = {name:np.full_like(y,np.nan) for name in fitted}
        for key,p in fitted.items():
            estimates[key][~train] = p
        print(label,c,int((~train).sum()),flush=True)
    p = np.stack(list(estimates.values()))
    if not np.isfinite(p).all():
        raise ValueError("Missing out-of-fold values")
    return list(estimates),p


def support_gap(table,weights):
    """Mean differences by support and after balancing shared cells by effective size."""
    blocks = (weights@table.reshape(len(table),-1)).reshape(len(weights),-1,2,3)
    total = blocks.sum(axis=1)
    rates = total[:,:,1:]/total[:,:,:1]
    raw = rates[:,1]-rates[:,0]
    n = blocks[:,:,:,0]
    size = n.prod(axis=2)/np.maximum(1,n.sum(axis=2))
    if (size.sum(1)<=0).any():
        raise ValueError("No shared cells")
    rates = blocks[:,:,:,1:]/np.maximum(1,n[:,:,:,None])
    adjusted = np.einsum("ij,ijk->ik",size,rates[:,:,1]-rates[:,:,0])/size.sum(1)[:,None]

    def contrasts(arms):
        return np.column_stack((arms,arms[:,1]-arms[:,0]))

    return contrasts(raw),contrasts(adjusted)


def losses(targets,forecasts,chromosome,order,spec):
    """Combine predictions before absolute deviation. Average over splits last."""
    total = 0.
    by_split = []
    for k in range(targets.shape[1]):
        block,counts = arm_losses(targets[:,k:k+1],forecasts[:,:,k:k+1],chromosome,order,spec)
        total += block
        by_split.append(block.sum(0)/counts.sum())
    return total/targets.shape[1],counts,np.array(by_split)


def inputs(folder):
    root = folder.parent
    test = root/"2026-12-18-systems-polysomes-test"
    issue = root/"2026-12-18-systems-polysomes"/"issued"
    if geo.digest(test/"scored.json")!=SCORES:
        raise ValueError("Changed historical comparison")
    ref,labels,prior = load_inputs(test,REFERENCE)
    archive = test/"private"
    hgnc = root/"2026-12-18-systems-phosphosites"/"public"/"hgnc_complete_set.txt"
    if (geo.digest(hgnc)!=geo.SOURCE["hgnc"] or any(
            geo.digest(archive/key)!=pin for key,pin in geo.RAW.items())):
        raise ValueError("Changed annotation or archive")
    keep = ref["complete"]
    if keep.sum()!=14319:
        raise ValueError("Changed eligibility")
    genes = ref["genes"][keep]
    with hgnc.open() as catalog, (archive/"platform.txt").open(encoding="latin1") as platform:
        mapping = geo.annotation(platform,csv.DictReader(catalog,delimiter="\t"),genes)
    log,detected,count = pretreatment(archive/"GSE20277_RAW.tar",ref["run_ids"],mapping,len(genes))
    if not np.isfinite(log).all() or np.any(count<ref["probe_count"][keep]):
        raise ValueError("Invalid baseline mapping")
    with np.load(issue/"diagnostics.npz") as f:
        bio = np.column_stack([ref["support"],ref["source_complete"],np.log2(f["lengths"]),
                               np.where(np.isfinite(f["d"]),f["d"],0.),f["loading"],f["latent"]] +
                              [prior[labels.index(key)] for key in ("occupancy","center_rna",
                               "center_footprint","center_te","center_author_te","ridge","trees")])[keep]
    if not np.isfinite(bio).all():
        raise ValueError("Unavailable source features")
    levels = ref["levels"][:2,:,:,keep]
    baseline = levels[:,0].mean(1).T
    return dict(log=log,detected=detected,count=count,retained=ref["probe_count"][keep],
                bio=bio,prior=prior[:,keep],labels=np.array(labels),genes=genes,
                chromosome=ref["chromosome"][keep],levels=levels,baseline=baseline,y=ref["y"][keep])


def issue(folder):
    if geo.digest(folder/"plan.md")!=PLAN:
        raise ValueError("Protocol changed")
    shared = inputs(folder)
    for label in ["disjoint","coupled"]:
        assay,arms = rotations(shared["log"],shared["detected"],shared["count"],shared["levels"],
                               coupled=label=="coupled")
        y = arms[:,:,1]-arms[:,:,0]
        np.testing.assert_allclose(y.mean(1),shared["y"],atol=2e-14)
        names,p = crossfit(assay,shared["bio"],y,shared["chromosome"],label)
        with (folder/(label+".npz")).open("xb") as f:
            np.savez_compressed(f,genes=shared["genes"],names=np.array(names),predictions=p)
    with (folder/"fitted.json").open("x") as f:
        json.dump(dict(plan=PLAN,reference=REFERENCE,scores=SCORES,code=geo.digest(Path(__file__)),
                       files={name:geo.digest(folder/name) for name in ("disjoint.npz","coupled.npz")}),
                  f,indent=2,sort_keys=True)
        f.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    issue(parser.parse_args().folder)

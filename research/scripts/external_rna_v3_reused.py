"""Leave two perturbations out of GSE308682 using disjoint control-guide pools."""
import argparse
import csv
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.io import mmread

from external_rna_v2 import identity_statistics, row_error, sha
from external_rna_v3 import fit_forecasts, PRIMARY


def prepare(prior, folder):
    with gzip.open(prior / "GSE308682_filtered_features.tsv.gz", "rt") as stream:
        identifiers, names, types = (np.array(col) for col in zip(*csv.reader(stream, delimiter="\t")))
    with gzip.open(prior / "GSE308682_filtered_matrix.mtx.gz", "rb") as stream:
        counts = mmread(stream).tocsr()
    rna = counts[types=="Gene Expression"]
    feature_names = names[types=="Gene Expression"]
    guide_names = names[types=="CRISPR Guide Capture"]
    guide = counts[types=="CRISPR Guide Capture"].toarray()
    depth = np.asarray(rna.sum(axis=0)).ravel()
    detected = rna.getnnz(axis=0)
    mito = np.asarray(rna[np.char.startswith(feature_names,"MT-")].sum(axis=0)).ravel()
    assignment = guide_names[guide.argmax(0)]
    abundance = guide.max(0)
    passes = ((detected>400) & (detected<7000) & (depth<60000) & (mito<0.1*depth)
              & (abundance>=10) & (abundance>=0.8*guide.sum(0)))
    ctrl = sorted(n for n in guide_names if n.startswith("CTRL"))
    subsets = {"pilot":ctrl[:len(ctrl)//2],"held":ctrl[len(ctrl)//2:]}
    labels = np.array([n.rsplit("-",1)[0] for n in assignment])
    with np.load(prior/"independent_forecasts.npz") as bank:
        targets = bank["targets"].tolist()
        rna_ids = {g:i for i,g in enumerate(identifiers[types=="Gene Expression"])}
        genes = [g for g in bank["genes"] if g in rna_ids and feature_names[rna_ids[g]] not in targets]
        idx = {g:i for i,g in enumerate(bank["genes"])}
        axis = [idx[g] for g in genes]
        panel = rna[[rna_ids[g] for g in genes]].T.tocsr()
        pools, ncontrols = {}, {}
        for key, designs in subsets.items():
            rows = np.flatnonzero(passes & np.isin(assignment,designs))
            if len(rows)<20:raise ValueError("Inadequate control pool")
            ncontrols[key]=len(rows)
            ctrl_fraction = panel[rows].multiply((1 / depth[rows])[:,None]).tocsr()
            center = np.asarray(ctrl_fraction.mean(0)).ravel()
            sd = np.sqrt(np.maximum(0,np.asarray(ctrl_fraction.power(2).mean(0)).ravel()-center**2))
            outcome=[]
            for t in targets:
                rows=np.flatnonzero(passes&(labels==t))
                if len(rows)<20:raise ValueError("Inadequate target coverage")
                means=np.asarray(panel[rows].multiply((1 / depth[rows])[:,None]).mean(0)).ravel()
                outcome.append(np.divide(means-center,sd,out=np.full(len(sd),np.nan),where=sd>0))
            pools[key]=np.array(outcome)
        names = {"raw":"raw_donor_liu_single_source","day6":"raw_donor_liu_single_source",
                 "ridge":"linear_kernel_ridge","v2":"residual_transfer","liu_bilinear":"published_liu_bilinear"}
        forecasts = {k:bank[n][:,axis] for k,n in names.items()}
    np.savez_compressed(folder/"reused.npz", genes=genes,targets=targets,**forecasts,**pools)
    (folder/"reused_coverage.json").write_text(json.dumps(dict(designs=subsets,control_cells=ncontrols,
        targets={t:int(np.sum(passes & (labels==t))) for t in targets},
        raw_sha256=sha(prior/"GSE308682_filtered_matrix.mtx.gz"), historical_forecasts_sha256=sha(prior/"independent_forecasts.npz")),indent=2))


def score(folder):
    with np.load(folder/"reused.npz") as data:
        targets=data["targets"].tolist()
        features=["raw","day6","v2","ridge","liu_bilinear"]
        folds=[]
        for left,right in itertools.combinations(range(len(targets)),2):
            held=[left,right]
            train=[i for i in range(len(targets)) if i not in held]
            keep=np.isfinite(data["pilot"][train]).all(0)
            x={k:data[k][train][:,keep] for k in features}
            q={k:data[k][held][:,keep] for k in features}
            cfg, forecasts=fit_forecasts(x,data["pilot"][train][:,keep],q)
            observed=data["held"][held][:,keep]
            scores={k:dict(mae=row_error(observed,v).tolist(),identity=identity_statistics(observed,v)[0].tolist())
                    for k,v in forecasts.items()}
            folds.append(dict(targets=[targets[i] for i in held],pilot_selected=cfg[PRIMARY],scores=scores))
        means={name:{metric:float(np.mean([fold["scores"][name][metric] for fold in folds]))
                     for metric in ["mae","identity"]} for name in folds[0]["scores"]}
    (folder/"reused_scores.json").write_text(json.dumps(dict(folds=folds,means=means,
              input_sha256=sha(folder/"reused.npz"),source_sha256=sha(Path(__file__))),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["prepare","score"]);p.add_argument("folder",type=Path)
    p.add_argument("prior",nargs="?",type=Path);args=p.parse_args()
    if args.mode=="prepare":prepare(args.prior,args.folder)
    else:score(args.folder)

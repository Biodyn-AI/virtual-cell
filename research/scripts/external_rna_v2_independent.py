"""Freeze and directly score the established blood-cell transfer model in GSE308682."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
from scipy.io import mmread

from external_rna_v2 import PRIMARY,model_predictions,row_error,identity_statistics,sha
from external_rna_v2_data import FILE


def freeze(root):
    import h5py
    from external_rna_v2_published import original
    d=root/"independent";r=json.loads((root/"registration.json").read_text())
    with gzip.open(d/'GSE308682_feature_reference.csv.gz','rt') as stream:
        refs=[row["id"] for row in csv.DictReader(stream)]
    targets=sorted({g.rsplit('-',1)[0] for g in refs if not g.startswith('CTRL')})
    with np.load(root/"frozen/K562_day6_fit.npz") as fit:
        genes=fit["genes"].tolist(); x=fit["x"];y=fit["y"];train=fit["train_targets"].tolist()
    if set(targets)&set(r["targets"]["K562_day6"]):raise ValueError("Unexpected historical target overlap")
    with h5py.File(root/"source"/FILE["source"]) as f:
        cols={g:i for i,g in enumerate(f["var/gene_id"].asstr()[:])}
        select=[cols[g] for g in genes]
        source=[]
        for t in targets:
            rows,weights=zip(*r["files"]["source"][t])
            source.append(np.average([f["X"][i][select] for i in rows],axis=0,weights=weights))
    source=np.array(source)
    with np.load(root/"development/source.npz") as f,np.load(root/"development/K562_day6.npz") as obs:
        train_axis={g:i for i,g in enumerate(f["genes"].tolist())}
        idx=[train_axis[g] for g in genes]
        unique=f["targets"].tolist();valid=[t for t in obs["targets"].tolist() if r["splits"][t]=="validation"]
        xval=f["effect"][[unique.index(t) for t in valid]][:,idx]
        yval=obs["effect"][[obs["targets"].tolist().index(t) for t in valid]][:,idx]
        src_df=pd.DataFrame(f["effect"][:,idx],index=unique,columns=genes)
    if not np.isfinite(source).all():raise ValueError("Nonfinite external donor query")
    tuned,models=model_predictions(x,y,np.vstack([xval,source]),yval)
    initial=json.loads((root/"frozen/seal.json").read_text())["forecasts"]["K562_day6"]["settings"]
    if any(v["settings"]!=initial[k]["settings"] for k,v in tuned.items()):
        raise ValueError("K562 calibration failed to reproduce original choices")
    models.update(raw_quarter=source*.25,raw_sixteenth=source/16)
    m=original(root/"source/liu_linear.py")
    # Include new measured donor identities only once in the upstream unsupervised donor embedding.
    new=[i for i,t in enumerate(targets) if t not in src_df.index]
    if new:src_df=pd.concat([src_df,pd.DataFrame(source[new],index=[targets[i] for i in new],columns=genes)])
    z=m.perturbation_embedding({"source":src_df},"K562_day6",m.K_PERT)
    a=m.gene_embedding(y.T,genes,m.K_PERT).to_numpy()
    k,b=m._solve_bilinear_ridge(y.T,a,z.loc[train].to_numpy().T,m.RIDGE_ALPHA)
    models["published_liu_bilinear"]=(a@k@z.loc[targets].to_numpy().T).T+b
    outfile=d/"independent_forecasts.npz"
    np.savez_compressed(outfile,targets=targets,genes=genes,**models)
    return dict(forecasts=sha(outfile),plan=sha(Path(__file__).resolve().parents[1]/"docs/external_rna_v2_independent_plan.md"),
                script=sha(Path(__file__)),four_screen_seal=sha(root/"frozen/seal.json"),targets=targets)


def measure(root):
    d=root/"independent";f=np.load(d/"independent_forecasts.npz")
    seal=json.loads((d/'independent_seal.json').read_text())
    if sha(d/"independent_forecasts.npz")!=seal["forecasts"] or sha(Path(__file__))!=seal["script"]:
        raise ValueError("Sealed forecast or observation/scoring code changed")
    with gzip.open(d/"GSE308682_filtered_features.tsv.gz","rt") as file: feat=list(csv.reader(file,delimiter="\t"))
    with gzip.open(d/"GSE308682_filtered_matrix.mtx.gz","rb") as file: counts=mmread(file).tocsr()
    ids,names,types=(np.array(v) for v in zip(*feat))
    if counts.shape[0]!=len(feat) or not np.all(counts.data>=0):raise ValueError("Unexpected feature/count dimensions")
    genes=types=="Gene Expression";guides=types=="CRISPR Guide Capture"
    rna=counts[genes]; guide=counts[guides].toarray()
    total=np.asarray(rna.sum(axis=0)).ravel(); detected=np.asarray(rna.getnnz(axis=0));mt=names[genes]
    mito=np.asarray(rna[np.array([g.startswith("MT-") for g in mt])].sum(axis=0)).ravel()
    rna_qc=(detected>400)&(detected<7000)&(total<60000)&(mito<.1*total)
    dominant=guide.argmax(axis=0);maximum=guide.max(axis=0);all_guides=guide.sum(axis=0)
    guide_names=names[guides]
    labels=np.array(["control" if guide_names[i].startswith("CTRL") else guide_names[i].rsplit("-",1)[0] for i in dominant])
    symbols={a:b for a,b in zip(ids,names)}
    index={g:i for i,g in enumerate(ids[genes])}
    targets=f["targets"].tolist();axis=f["genes"].tolist()
    eligible=[i for i,g in enumerate(axis) if g in index and symbols[g] not in targets]
    selected=rna[[index[axis[i]] for i in eligible]].T.tocsr()
    data={}
    for label,floor,purity in [("primary",10,.8),("relaxed",5,.7),("strict",20,.9)]:
        passed=rna_qc&(maximum>=floor)&(maximum>=purity*all_guides)
        controls=np.flatnonzero(passed&(labels=="control"))
        if len(controls)<20:raise ValueError("Insufficient negative controls")
        # Ratios use the full RNA library even though only the registered features are scored.
        ratios=selected[controls].multiply((1.0/total[controls])[:,None]).tocsr()
        center=np.asarray(ratios.mean(axis=0)).ravel()
        variance=np.asarray(ratios.power(2).mean(axis=0)).ravel()-center**2
        keep=variance>0
        roster=[];truth=[];n={}
        for t in targets:
            ix=np.flatnonzero(passed&(labels==t));n[t]=int(len(ix))
            if len(ix)<20:continue
            group=selected[ix].multiply((1.0/total[ix])[:,None])
            truth.append((np.asarray(group.mean(axis=0)).ravel()[keep]-center[keep])/np.sqrt(variance[keep]))
            roster.append(t)
        qs=[targets.index(t) for t in roster]
        truth=np.array(truth)
        if len(qs)<2:raise ValueError("Insufficient targets")
        metrics={}
        for method in f.files:
            if method in ("targets","genes"):continue
            forecast=f[method][qs][:,eligible][:,keep].astype(float)
            margin,_=identity_statistics(truth,forecast)
            errs=row_error(truth,forecast)
            metrics[method]=dict(mae=float(errs.mean()),identity=float(margin.mean()),target_mae=errs.tolist(),
                                  target_identity=margin.tolist())
        np.savez_compressed(d/(label+"_observed.npz"),targets=roster,genes=np.array(axis)[eligible][keep],observed=truth)
        data[label]=dict(targets=roster,counts=n,controls=len(controls),genes=int(keep.sum()),metrics=metrics)
    return dict(seal_sha256=sha(d/'independent_seal.json'),matrix_sha256=sha(d/"GSE308682_filtered_matrix.mtx.gz"),scores=data)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("mode",choices=["freeze","score"]);cli.add_argument("root",type=Path)
    a=cli.parse_args();name="independent_seal.json" if a.mode=="freeze" else "independent_scores.json"
    result=freeze(a.root) if a.mode=="freeze" else measure(a.root)
    path=a.root/"independent"/name;path.write_text(json.dumps(result,indent=2));print(sha(path))

"""Form a complete blinded bank, then score it only against the registered native p53 frame."""
import argparse
import json
from pathlib import Path
import numpy as np
from repeat_p53_early_review import strongest_interval
from repeat_p53_feedback import scales
from repeat_p53_nuclear import history, native_groups, score_groups
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def validate_public(bank, ids):
    q=np.asarray(bank["quantiles"],float)
    median=np.flatnonzero(np.isclose(q,.5,atol=1e-7))
    mid=(q>=.1-1e-7)&(q<=.9+1e-7)
    values=np.asarray(bank["values"])
    subset=bank["step3_quantiles"]
    if (len(median)!=1 or not mid.any() or subset.shape!=(len(ids),len(q)) or
        not np.array_equal(bank["ids"],ids) or bank["names"].tolist()!=["median","central_mean"]):
        raise ValueError("Public prediction IDs, functionals or quantile rows differ")
    repeated=np.column_stack([subset[:,median[0]],subset[:,mid].mean(axis=1)])
    if not np.isfinite(values).all() or not np.allclose(values,repeated,rtol=3e-6,atol=1e-6):
        raise ValueError("Public third-step functionals do not reproduce the retained quantiles")


def assemble(archive,site):
    projection=archive/(site+"_early.npz")
    conventional=archive/(site+"_conventional.npz")
    certificate=json.loads(conventional.with_suffix(".json").read_text())
    if certificate["sha256"]!=digest(conventional) or certificate["packet"]!=digest(projection):raise ValueError("Conventional receipt mismatch")
    with np.load(projection,allow_pickle=False) as early, np.load(conventional,allow_pickle=False) as fit:
        ids=early["ids"];names=fit["names"].tolist();cols=[fit["n19"]]
        if not np.array_equal(ids,fit["ids"]):raise ValueError("Unexpected order")
    files=[projection,conventional,conventional.with_suffix(".json")]
    for engine in ("chronos2","chronos3"):
        path=archive/"public"/f"{site}_{engine}.npz"
        with np.load(path,allow_pickle=False) as bank:
            validate_public(bank,ids);names.extend(f"{engine}/{x}" for x in bank["names"]);cols.append(bank["values"])
        files.extend([path,path.with_suffix(".json")])
    matrix=np.column_stack(cols)
    if len(set(names))!=len(names) or matrix.shape!=(len(ids),len(names)):raise ValueError("Invalid complete matched bank")
    merged=archive/(site+"_frozen.npz")
    save_npz(merged,dict(ids=ids,names=np.asarray(names),values=matrix))
    return files+[merged]


def freeze(archive):
    selection=archive/"early_review.json"
    files=[selection,archive/"registration.md",archive/"public_registration.md"]
    selected=json.loads(selection.read_text())["nominee"]
    for site in ("harvard","minnesota"):files+=assemble(archive,site)
    save_json(archive/"issue_manifest.json",dict(files={str(p.relative_to(archive)):digest(p) for p in files},nominee=selected))


def score(archive,output):
    manifest=archive/"issue_manifest.json"
    signed=json.loads((archive/"issue_restore.json").read_text())
    if signed.get("issue_manifest")!=digest(manifest) or not signed.get("release_sha256"):
        raise ValueError("Restore a signed two-laboratory issuance before scoring")
    frozen=json.loads(manifest.read_text())
    for name,value in frozen["files"].items():
        if digest(archive/name)!=value:raise ValueError(f"Frozen file changed: {name}")
    result={}
    for site in ("harvard","minnesota"):
        native_ids=[];target=[]
        for ids,_,_,measurements,cadence in native_groups(archive,site):
            _,eligible=history(measurements,cadence)
            native_ids.extend(ids[eligible]);target.extend(measurements[eligible,840//cadence])
        y=np.array(target,dtype=float);observed=np.isfinite(y)
        with np.load(archive/(site+"_early.npz"),allow_pickle=False) as early, np.load(archive/(site+"_frozen.npz"),allow_pickle=False) as predictions:
            ids=early["ids"]
            if not np.array_equal(ids,native_ids) or not np.array_equal(ids,predictions["ids"]):raise ValueError("Native target order mismatch")
            field,cell=early["field"],early["cell"];names=predictions["names"].tolist();nom=names.index(frozen["nominee"])
            raw=abs(predictions["values"][observed]-y[observed,None])
            width=scales(early["early"])[observed];active=field[observed];cells=cell[observed]
            levels, grouped=score_groups(raw/width[:,None],active,cells)
            _, native=score_groups(raw,active,cells)
            mean=grouped.mean(axis=0);raw_mean=native.mean(axis=0)
            if set(levels)!=set(field):raise ValueError("One registered condition has no observations")
            peers=[i for i in range(len(names)) if i!=nom];best=min(peers,key=lambda i:mean[i])
            per_method={}
            rng=np.random.default_rng(72)
            n=len(levels)
            idx=(np.stack(np.meshgrid(*([np.arange(3)]*3)),axis=-1).reshape(-1,3)
                 if n==3 else rng.integers(n,size=(10000,n)))
            boot=grouped[idx].mean(axis=1)
            for i,name in enumerate(names):
                per_method[name]=dict(normalized=float(mean[i]),raw=float(raw_mean[i]),
                    gain_vs_nominee=float(mean[nom]-mean[i]),
                    paired_95_vs_nominee=np.percentile(boot[:,nom]-boot[:,i],[2.5,97.5]).tolist(),
                    by_group=grouped[:,i].tolist())
            result[site]=dict(issued=len(ids),observed=int(observed.sum()),groups=levels.tolist(),
                  coverage={g:dict(issued=int(sum(field==g)),observed=int(sum((field==g)&observed))) for g in levels},
                  winner=names[best],rank=int(1+sum(mean<mean[nom])),normalized=float(mean[nom]),
                  gain_over_best=float(mean[best]-mean[nom]),reselected_95=strongest_interval(grouped,nom),
                  comparison=per_method)
            save_npz(archive/(site+"_outcomes.npz"),dict(ids=ids,target=y,observed=observed))
    save_json(output,dict(nominee=frozen["nominee"],issue=digest(manifest),release=signed["release_sha256"],sites=result))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("archive",type=Path);cli.add_argument("action",choices=("freeze","score"))
    args=cli.parse_args()
    if args.action=="freeze":freeze(args.archive)
    else:score(args.archive,args.archive/"held_results.json")

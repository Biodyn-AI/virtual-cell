"""Seal and review the new Minnesota single-dose NCS acquisition against all biological and statistical controls."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from repeat_p53_feedback import scales
from repeat_p53_radiation_score import summarize
from repeat_p53_score import validate_public
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

SITE="minnesota_mcf7_20220524"
NOMINEE="blend_oscillator_innovation_gradient_absolute"


def freeze(directory):
    packet=directory/(SITE+"_early.npz");files={packet.name:digest(packet)}
    with np.load(packet,allow_pickle=False) as history:ids=history["ids"]
    names=[];columns=[]
    for group in ("conventional","ode","stochastic","chronos2","chronos3"):
        public=group.startswith("chronos");path=(directory/"public" if public else directory)/(SITE+"_"+group+".npz")
        receipt=path.with_suffix(".json");cert=json.loads(receipt.read_text())
        if cert["packet_sha256" if public else "packet"]!=digest(packet) or cert["output_sha256" if public else "sha256"]!=digest(path):
            raise ValueError(f"{group} has an inconsistent source or output receipt")
        with np.load(path,allow_pickle=False) as bank:
            if not np.array_equal(bank["ids"],ids):raise ValueError("Native receiving IDs differ")
            if public:validate_public(bank,ids)
            names.extend([group+"/"+s for s in bank["names"]] if public else bank["names"].tolist())
            columns.append(bank["n19"] if group=="conventional" else bank["values"])
        for f in (path,receipt):files[str(f.relative_to(directory))]=digest(f)
    values=np.column_stack(columns)
    if len(set(names))!=len(names) or values.shape!=(53,len(names)) or len(names)<107 or not np.isfinite(values).all():raise ValueError("Incomplete new native roster")
    out=directory/(SITE+"_frozen.npz");save_npz(out,dict(ids=ids,names=np.array(names),values=values));files[out.name]=digest(out)
    for name in ("repeat_p53_ncs_replication.md","published_ncs_deterministic.npz","original_ncs_stochastic.npz","original_ncs_stochastic.json","original_ncs_dsb_traces.npz","original_ncs_dsb_traces.json"):
        files[name]=digest(directory/name)
    save_json(directory/"issue_manifest.json",dict(files=files,nominee=NOMINEE,named_competitor="gradient_absolute"))


def score(directory):
    seal=json.loads((directory/"issue_restore.json").read_text());manifest=directory/"issue_manifest.json"
    if not seal["release_sha256"] or seal["issue_manifest"]!=digest(manifest):raise ValueError("No restored native issue")
    spec=json.loads(manifest.read_text())
    for name,expected in spec["files"].items():
        if digest(directory/name)!=expected:raise ValueError(name)
    meta=json.loads((directory/(SITE+"_early.json")).read_text());ids=[];response=[]
    for name,expected in sorted(meta["sources"].items()):
        path=directory/"phase_reset"/name
        if digest(path)!=expected:raise ValueError("Original native acquisition changed")
        source=loadmat(path,simplify_cells=True)["measurements_samplepts"]
        values=source["singleCellTraces"];rows=(np.isfinite(values[:,:73:4])&(values[:,:73:4]>=0)).all(axis=1)
        for row,v in zip(source["cellAnnotation"][rows],values[rows,84],strict=True):
            ids.append(f"{row[0]}_{row[1]}_{row[2]}");response.append(v if np.isfinite(v) and v>=0 else np.nan)
    y=np.array(response);observed=np.isfinite(y)
    with np.load(directory/(SITE+"_frozen.npz"),allow_pickle=False) as forecasts,np.load(directory/(SITE+"_early.npz"),allow_pickle=False) as early:
        if not np.array_equal(ids,forecasts["ids"]) or not np.array_equal(early["ids"],ids):raise ValueError("Native IDs differ after restoration")
        labels=early["field"];levels=np.unique(labels);names=forecasts["names"].tolist()
        errors=abs(forecasts["values"][observed]-y[observed,None]);scaled=errors/scales(early["early"])[observed,None]
        mask=labels[observed]
        if set(mask)!=set(levels):raise ValueError("A field lacks native outcomes and needs explicit coverage reporting")
        raw=np.stack([errors[mask==g].mean(axis=0) for g in levels])
        group=np.stack([scaled[mask==g].mean(axis=0) for g in levels])
    estimates={k:summarize(names,k,group,raw,levels) for k in (NOMINEE,"gradient_absolute")}
    save_npz(directory/(SITE+"_outcomes.npz"),dict(ids=np.array(ids),target=y,observed=observed))
    save_json(directory/"held_results.json",dict(release=seal["release_sha256"],issue=digest(manifest),source=meta["rows"],issued=len(ids),
        observed=int(observed.sum()),coverage={g:dict(issued=int(sum(labels==g)),observed=int(sum(observed&(labels==g)))) for g in levels},
        studies=1,preparations=1,fields=len(levels),estimates=estimates))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("directory",type=Path);cli.add_argument("action",choices=("freeze","score"));a=cli.parse_args()
    (freeze if a.action=="freeze" else score)(a.directory)

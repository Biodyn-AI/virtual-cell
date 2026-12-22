"""Compare two signed readout banks for exactly the same raw coordinates and source cells."""
import argparse
import json
from pathlib import Path
import numpy as np
from repeat_p53_feedback import scales
from repeat_p53_paired_readouts import READOUTS,outcomes
from repeat_p53_radiation_score import NOMINEE,summarize
from repeat_p53_score import validate_public
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def freeze(root):
    files={};roster=None;reference_ids=None
    for group in READOUTS:
        packet=root/(group+"_early.npz");files[packet.name]=digest(packet)
        with np.load(packet,allow_pickle=False) as history:ids=history["ids"]
        if reference_ids is not None and not np.array_equal(reference_ids,ids):raise ValueError("Paired source IDs differ")
        reference_ids=ids;names=[];matrix=[]
        for kind in ("conventional","ode","chronos2","chronos3"):
            public=kind.startswith("chronos")
            f=(root/"public" if public else root)/(group+"_"+kind+".npz");cert=f.with_suffix(".json")
            meta=json.loads(cert.read_text())
            if meta["packet_sha256" if public else "packet"]!=digest(packet) or meta["output_sha256" if public else "sha256"]!=digest(f):raise ValueError("Bank checksum differs")
            with np.load(f,allow_pickle=False) as values:
                if not np.array_equal(values["ids"],ids):raise ValueError("Per-track bank differs")
                if public:validate_public(values,ids)
                names.extend([kind+"/"+n for n in values["names"]] if public else values["names"].tolist())
                matrix.append(values["values"])
            for p in (f,cert):files[str(p.relative_to(root))]=digest(p)
        if len(set(names))!=70 or roster is not None and roster!=names:raise ValueError("Receiving competitor sets differ")
        roster=names;all_values=np.column_stack(matrix)
        if all_values.shape!=(len(ids),70) or not np.isfinite(all_values).all():raise ValueError("Incomplete paired field")
        dest=root/(group+"_frozen.npz");save_npz(dest,dict(ids=ids,values=all_values,names=np.array(names)));files[dest.name]=digest(dest)
    for name in ("projections.json","repeat_p53_irradiation_paired_readouts.md"):files[name]=digest(root/name)
    save_json(root/"issue_manifest.json",dict(files=files,nominee=NOMINEE,tracks=len(reference_ids),methods=len(roster)))


def score(root):
    seal=json.loads((root/"issue_restore.json").read_text());m=root/"issue_manifest.json"
    if not seal["release_sha256"] or digest(m)!=seal["issue_manifest"]:raise ValueError("Paired plans have no recovered issue")
    frozen=json.loads(m.read_text())
    for name,expected in frozen["files"].items():
        if digest(root/name)!=expected:raise ValueError(name)
    target=outcomes(root);cases={};losses={};raws={};ys={}
    for group in READOUTS:
        y=target[group];observed=np.isfinite(y)
        with np.load(root/(group+"_early.npz"),allow_pickle=False) as early,np.load(root/(group+"_frozen.npz"),allow_pickle=False) as bank:
            ids=early["ids"];names=bank["names"].tolist()
            native=abs(y[:,None]-bank["values"]);normalized=native/scales(early["early"])[:,None]
        losses[group]=normalized;raws[group]=native;ys[group]=observed
        if not observed.any():raise ValueError("No common cells measured for this paired technical sensitivity")
        rng=np.random.default_rng(74);boot=rng.integers(observed.sum(),size=(4000,observed.sum()))
        boot_mean=np.concatenate([normalized[observed][part].mean(axis=1) for part in np.array_split(boot,20)])
        cases[group]=summarize(names,NOMINEE,normalized[observed].mean(axis=0,keepdims=True),native[observed].mean(axis=0,keepdims=True),["P45"],boot_mean)
        cases[group].update(issued=len(ids),observed=int(sum(observed)))
        save_npz(root/(group+"_outcomes.npz"),dict(ids=ids,target=y,observed=observed))
    pixels,table=READOUTS;both=ys[pixels]&ys[table];delta=losses[pixels][both]-losses[table][both]
    if not len(delta):raise ValueError("No shared endpoint")
    samples=np.random.default_rng(74).integers(len(delta),size=(4000,len(delta)))
    repeated=np.concatenate([delta[part].mean(axis=1) for part in np.array_split(samples,20)])
    contrast={n:dict(pixel_minus_table=float(delta[:,j].mean()),conditional_pair_95=np.percentile(repeated[:,j],[2.5,97.5]).tolist()) for j,n in enumerate(names)}
    save_json(root/"held_results.json",dict(issue=digest(m),release=seal["release_sha256"],nominee=NOMINEE,one_physical_field=True,
             common_measured=int(both.sum()),cases=cases,within_cell_contrast=contrast))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("root",type=Path);cli.add_argument("action",choices=("freeze","score"));a=cli.parse_args()
    (freeze if a.action=="freeze" else score)(a.root)

"""Seal and score every registered Nutlin forecast against the deposited 20-hour reading."""
import argparse
import json
from pathlib import Path
import numpy as np
from repeat_p53_feedback import scales
from repeat_p53_nutlin_forecast import CANDIDATES
from repeat_p53_nutlin_source import PRIMARY, SENSITIVITIES, NEARBY, panel
from repeat_p53_radiation_score import summarize, unavailable
from repeat_p53_score import validate_public
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def specs(folder):
    result = {}
    for catalog in ("earlier", "nearby_earlier"):
        result.update(json.loads((folder/(catalog+".json")).read_text())["groups"])
    return result


def selection(folder):
    risk = {}
    for group in PRIMARY:
        name = group+"_native"
        with np.load(folder/(name+"_early.npz"),allow_pickle=False) as x, np.load(folder/(name+"_conventional.npz"),allow_pickle=False) as f:
            if not np.array_equal(x["ids"],f["ids"]):
                raise ValueError("Historical source identities changed")
            cols = [f["names"].tolist().index(m) for m in (*CANDIDATES,"phase_boosting")]
            errors = []
            for n in (11,13,15,16):
                err = abs(f["n"+str(n)][:,cols]-x["early"][:,n+2,None])/scales(x["early"][:,:n])[:,None]
                errors.append(np.stack([err[x["field"]==g].mean(axis=0) for g in np.unique(x["field"])]).mean(axis=0))
            risk[group] = np.mean(errors,axis=0)
    labs = [risk[PRIMARY[0]],np.mean([risk[g] for g in PRIMARY[1:]],axis=0)]
    ratio = np.max(np.stack([v[:-1]/v[-1] for v in labs]),axis=0)
    winner = CANDIDATES[int(np.argmin(ratio))]
    save_json(folder/"selection.json", dict(nominee=winner, candidates=list(CANDIDATES),best_worst_ratio=float(np.min(ratio)),
        all_worst_ratios=dict(zip(CANDIDATES,ratio.tolist(),strict=True)),
        errors={g:dict(zip((*CANDIDATES,"phase_boosting"),v.tolist(),strict=True)) for g,v in risk.items()}))
    return winner


def freeze(folder):
    selection(folder)
    files = {};reference = None
    for group,info in specs(folder).items():
        packet=folder/(group+"_early.npz")
        if digest(packet)!=info["packet"]:raise ValueError("Native packet hash differs")
        with np.load(packet,allow_pickle=False) as x: ids=x["ids"]
        names=[];values=[]
        for kind in ("conventional","ode","chronos2","chronos3"):
            public=kind.startswith("chronos")
            bank=(folder/"public" if public else folder)/(group+"_"+kind+".npz")
            receipt=bank.with_suffix(".json");record=json.loads(receipt.read_text())
            if record["packet_sha256" if public else "packet"]!=info["packet"] or record["output_sha256" if public else "sha256"]!=digest(bank):
                raise ValueError(f"{group} {kind} bank is not bound to the packet")
            with np.load(bank,allow_pickle=False) as f:
                if not np.array_equal(ids,f["ids"]):raise ValueError("Forecast row identity differs")
                if public:validate_public(f,ids)
                names.extend([kind+"/"+n for n in f["names"]] if public else f["names"].tolist())
                values.append(f["n19"] if kind=="conventional" else f["values"])
            for p in (packet,bank,receipt):files[str(p.relative_to(folder))]=digest(p)
        if len(set(names))!=69 or reference is not None and names!=reference:raise ValueError("Incomplete method roster")
        reference=names
        matrix=np.column_stack(values)
        if matrix.shape!=(len(ids),69) or not np.isfinite(matrix).all():raise ValueError("Incomplete forecasts")
        out=folder/(group+"_frozen.npz");save_npz(out,dict(ids=ids,names=np.array(names),values=matrix));files[out.name]=digest(out)
    for n in ("repeat_p53_nutlin_periodic_plan.md","earlier.json","nearby_earlier.json","verification.json","selection.json","published_ode_profiles.json","published_ode_profiles.npz"):
        files[n]=digest(folder/n)
    save_json(folder/"issue_manifest.json",dict(files=files,groups=len(specs(folder)),methods=reference,
                                                nominee=json.loads((folder/"selection.json").read_text())["nominee"]))


def summarize_fields(names, nominee, normalized, raw, fields):
    if len(fields) <= 4:
        return summarize(names, nominee, normalized, raw, fields)
    # Use the same draws and reduction order as the radiation benchmark, without
    # materializing 10,000 copies of every field and all 69 competing predictions.
    draws = np.random.default_rng(74).integers(len(fields), size=(10000, len(fields)))
    replicates = np.concatenate([normalized[part].mean(axis=1) for part in np.array_split(draws, 100)])
    return summarize(names, nominee, normalized, raw, fields, replicates)


def score(folder):
    restore=json.loads((folder/"issue_restore.json").read_text()); manifest=folder/"issue_manifest.json"
    if restore["issue_manifest"]!=digest(manifest):raise ValueError("Forecasts have not been independently restored")
    reg=json.loads(manifest.read_text())
    for name,value in reg["files"].items():
        if digest(folder/name)!=value:raise ValueError(f"Sealed forecast changed: {name}")
    nominees=reg["nominee"]; names=reg["methods"];acquisitions={};components={}
    for group in specs(folder):
        source,mode=group.rsplit("_",1)
        all_ids,fields,endpoint,verified,_=panel(folder.parent,source,np.array([1200]))
        with np.load(folder/(group+"_early.npz"),allow_pickle=False) as x, np.load(folder/(group+"_frozen.npz"),allow_pickle=False) as f:
            lookup={v:i for i,v in enumerate(all_ids)}
            ids=x["ids"];positions=np.array([lookup[v] for v in ids]);target=endpoint[positions,0]
            seen=np.isfinite(target) & (verified[positions,0] if mode=="native" else True)
            field=fields[positions]
            if not np.array_equal(field,x["field"]) or not np.array_equal(f["ids"],ids):raise ValueError("Measured roster differs")
            native=abs(f["values"][seen]-target[seen,None]);error=native/scales(x["early"])[seen,None]
        save_npz(folder/(group+"_outcomes.npz"),dict(ids=ids,observed=seen,target=target))
        labeled=np.unique(field)
        if set(field[seen])!=set(labeled):
            table=unavailable(names,labeled)
            for position, level in enumerate(labeled):
                active = field[seen] == level
                if active.any():
                    for j, method in enumerate(names):
                        table["methods"][method]["by_group"][position] = float(error[active, j].mean())
                        table["methods"][method]["raw_by_group"][position] = float(native[active, j].mean())
        else:
            byfield=np.stack([error[field[seen]==level].mean(axis=0) for level in labeled])
            raw=np.stack([native[field[seen]==level].mean(axis=0) for level in labeled])
            table=summarize_fields(names,nominees,byfield,raw,labeled);components[group]=(byfield.mean(axis=0),raw.mean(axis=0))
            if len(labeled)==1:
                indices=np.random.default_rng(79).integers(len(native),size=(4000,len(native)))
                boot=np.concatenate([error[b].mean(axis=1) for b in np.array_split(indices,20)])
                bt=summarize(names,nominees,byfield,raw,labeled,boot)
                table["within_roster_cell_reselected_95"]=bt["reselected_95"]
                table["within_roster_paired_95"]={n:bt["methods"][n]["paired_95_vs_nominee"] for n in names}
        table.update(issued=len(ids),observed=int(seen.sum()),coverage={k:dict(issued=int(sum(field==k)),
            observed=int(sum(seen & (field==k)))) for k in labeled})
        acquisitions[group]=table
    combined={}
    for title,segments in (("primary",PRIMARY),("11hour",SENSITIVITIES),("nearby",NEARBY)):
        for mode in ("native","complete"):
            for lab,selected in (("harvard",segments[:1]),("bethesda",segments[1:])):
                groups=[g+"_"+mode for g in selected]
                if all(g in components for g in groups):
                    combined[f"{title}_{mode}_{lab}"]=summarize(names,nominees,
                       *[np.stack([components[g][i] for g in groups]) for i in (0,1)],groups)
                else: combined[f"{title}_{mode}_{lab}"]=unavailable(names,groups)
    save_json(folder/"held_results.json",dict(nominee=nominees,release=restore["release_sha256"],issue=reg["files"]["selection.json"],
             acquisitions=acquisitions,comparisons=combined))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("folder",type=Path);cli.add_argument("action",choices=("select","freeze","score"))
    args=cli.parse_args();{"select":selection,"freeze":freeze,"score":score}[args.action](args.folder)

"""Freeze the same coupled rule in both studies and reopen the observed 90-minute p21 targets once."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from repeat_p21_coupling import CANDIDATES
from repeat_p21_ncs_source import receivers
from repeat_p53_nuclear import score_groups
from repeat_p53_nutlin_score import summarize_fields
from repeat_p53_radiation_score import unavailable
from repeat_p53_score import validate_public
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

PRIMARY_H="harvard_december2018"
SECONDARY="harvard_december2017"
MN=("minnesota_undated","minnesota_june23","minnesota_june25")
NATIVE="reyes_protein_flat_basal_driven_affine"
ABLATE="reyes_protein_flat_basal_constant_affine"
PLOTTED=NATIVE.replace("protein","transcript")
SITES={"harvard":[PRIMARY_H],"minnesota":list(MN),"harvard_secondary":[SECONDARY]}


def site_scale(histories):
    width=[np.ptp(np.percentile(z,[10,90],axis=1),axis=0) for z in histories]
    positive=np.concatenate(width);positive=positive[positive>0]
    floor=max(1e-10,.1*np.median(positive)) if len(positive) else 1.
    return [np.maximum(v,floor) for v in width],float(floor)


def all_scales(folder, end):
    widths={};floors={}
    for site,groups in SITES.items():
        historical=[]
        for g in groups:
            with np.load(folder/(g+"_early.npz"),allow_pickle=False) as x:historical.append(x["early"][:,:end])
        values,floors[site]=site_scale(historical)
        widths.update(zip(groups,values,strict=True))
    return widths,floors


def select(folder):
    groups=[PRIMARY_H,*MN]
    means={g:[] for g in groups}
    choices=(*CANDIDATES,"both_boosting")
    for end in (11,13,15,16):
        widths,_=all_scales(folder,end)
        for g in groups:
            packet=folder/(g+"_early.npz")
            bank=folder/(g+"_conventional.npz")
            certificate=json.loads(bank.with_suffix(".json").read_text())
            if (certificate["sha256"],certificate["packet"])!=(digest(bank),digest(packet)):raise ValueError(g)
            with np.load(packet,allow_pickle=False) as x,np.load(bank,allow_pickle=False) as f:
                if not np.array_equal(x["ids"],f["ids"]):raise ValueError(g)
                cols=[f["names"].tolist().index(m) for m in choices]
                e=abs(f["n"+str(end)][:,cols]-x["early"][:,end+2,None])/widths[g][:,None]
                _,v=score_groups(e,x["field"],x["cell"])
                means[g].append(v.mean(axis=0))
    metrics={g:np.mean(v,axis=0) for g,v in means.items()}
    risk=np.stack([metrics[PRIMARY_H],np.mean([metrics[g] for g in MN],axis=0)])
    relative=(risk[:,:-1]/risk[:,-1,None]).max(axis=0)
    nominee=CANDIDATES[int(relative.argmin())]
    save_json(folder/"selection.json",dict(nominee=nominee,ablation=nominee.replace("coupled","ablation"),
            worst_site_relative=dict(zip(CANDIDATES,relative.tolist(),strict=True)),
            historical={g:dict(zip(choices,v.tolist(),strict=True)) for g,v in metrics.items()}))


def freeze(folder):
    select(folder)
    earlier=json.loads((folder/"earlier.json").read_text())["groups"]
    selected=json.loads((folder/"selection.json").read_text())
    files={};roster=None
    for g,info in earlier.items():
        packet=folder/(g+"_early.npz")
        if digest(packet)!=info["packet"]:raise ValueError(g)
        with np.load(packet,allow_pickle=False) as x:ids=x["ids"]
        names=[];values=[]
        for kind in ("conventional","reyes","chronos2_p21","chronos2_both","chronos3_p21","chronos3_both","clock"):
            public=kind.startswith("chronos")
            bank=(folder/"public" if public else folder)/(g+"_"+kind+".npz")
            cert=bank.with_suffix(".json");receipt=json.loads(cert.read_text())
            if receipt["packet_sha256" if public else "packet"]!=info["packet"] or receipt["output_sha256" if public else "sha256"]!=digest(bank):raise ValueError((g,kind))
            with np.load(bank,allow_pickle=False) as f:
                if not np.array_equal(ids,f["ids"]):raise ValueError((g,kind))
                if public:validate_public(f,ids)
                names.extend([kind+"/"+m for m in f["names"]] if public else f["names"].tolist())
                values.append(f["n19"] if kind=="conventional" else f["values"])
            for p in (packet,bank,cert):files[str(p.relative_to(folder))]=digest(p)
        if len(set(names))!=112 or roster is not None and roster!=names:raise ValueError("Incomplete registered roster")
        roster=names;values=np.column_stack(values)
        if values.shape!=(len(ids),112) or not np.isfinite(values).all():raise ValueError(g)
        output=folder/(g+"_frozen.npz");save_npz(output,dict(ids=ids,names=np.array(names),values=values));files[output.name]=digest(output)
    for n in ("registration.md","public_registration.md","equation_controls.md","clock_controls.md","earlier.json","selection.json","reyes_trajectories.json","reyes_trajectories.npz","Reyesetalp21_simulation.m"):
        files[n]=digest(folder/n)
    save_json(folder/"issue_manifest.json",dict(files=files,methods=roster,nominee=selected["nominee"],ablation=selected["ablation"]))


def paired_contrast(grouped,names,on,off):
    a=names.index(on);b=names.index(off);diff=grouped[:,b]-grouped[:,a]
    ci=None
    if len(diff)>1:
        draws=(np.array(list(itertools.product(range(len(diff)),repeat=len(diff)))) if len(diff)<=4 else
               np.random.default_rng(80).integers(len(diff),size=(10000,len(diff))))
        ci=np.percentile(diff[draws].mean(axis=1),[2.5,97.5]).tolist()
    return dict(driven=on,ablated=off,gain=float(diff.mean()),group_gains=diff.tolist(),paired_95=ci)


def readout(names,nominee,ablation,grouped,raw,labels):
    entry=summarize_fields(names,nominee,grouped,raw,labels)
    # The later eight controls retain their own identifiable comparison and never
    # participate in the previously issued nominee selection.
    initial=summarize_fields(names[:104],nominee,grouped[:,:104],raw[:,:104],labels)
    entry["initial_104_methods"]={k:initial[k] for k in ("rank","strongest","normalized","gain_over_strongest","reselected_95")}
    entry["ablation_contrasts"]={label:paired_contrast(grouped,names,on,off) for label,on,off in
          (("challenger",nominee,ablation),("native_protein",NATIVE,ABLATE),("authors_plotted_transcript",PLOTTED,PLOTTED.replace("_driven_","_constant_")))}
    return entry


def score(folder):
    manifest=folder/"issue_manifest.json";seal=json.loads((folder/"issue_restore.json").read_text())
    if not seal["release_sha256"] or seal["issue_manifest"]!=digest(manifest):raise ValueError("No restored full prediction bank")
    reg=json.loads(manifest.read_text())
    for n,h in reg["files"].items():
        if digest(folder/n)!=h:raise ValueError(n)
    names=reg["methods"];nominee=reg["nominee"];ablation=reg["ablation"]
    widths,floors=all_scales(folder,19);records={};components={}
    for g,panels in receivers(folder.parent,np.array([630])):
        ids,fields,cells,values=(np.concatenate([p[i] for p in panels]) for i in (0,1,2,4))
        with np.load(folder/(g+"_early.npz"),allow_pickle=False) as x,np.load(folder/(g+"_frozen.npz"),allow_pickle=False) as f:
            lookup={v:i for i,v in enumerate(ids)};original=x["ids"]
            if not np.array_equal(f["ids"],original):raise ValueError(g)
            indices=np.array([lookup[v] for v in original]);y=values[indices,0];fields=fields[indices];cells=cells[indices]
            if not np.array_equal(x["field"],fields) or not np.array_equal(x["cell"],cells):raise ValueError(g)
            seen=np.isfinite(y)
            if g in MN:seen &= y>=0
            raw=abs(f["values"][seen]-y[seen,None]);scaled=raw/widths[g][seen,None]
        save_npz(folder/(g+"_outcomes.npz"),dict(ids=original,target=y,observed=seen))
        levels=np.unique(fields)
        observed_levels,v=score_groups(scaled,fields[seen],cells[seen]);_,u=score_groups(raw,fields[seen],cells[seen])
        if set(observed_levels)==set(levels):
            records[g]=readout(names,nominee,ablation,v,u,observed_levels);components[g]=(v.mean(axis=0),u.mean(axis=0))
        else:
            records[g]=unavailable(names,levels)
            for k,level in enumerate(observed_levels):
                j=levels.tolist().index(level)
                for i,m in enumerate(names):
                    records[g]["methods"][m]["by_group"][j]=float(v[k,i]);records[g]["methods"][m]["raw_by_group"][j]=float(u[k,i])
        records[g].update(issued=len(original),observed=int(seen.sum()),coverage={
              n:dict(issued=int(sum(fields==n)),observed=int(sum((fields==n)&seen))) for n in levels})
    labs={}
    for lab,groups in SITES.items():
        labs[lab]=(readout(names,nominee,ablation,*[np.stack([components[g][i] for g in groups]) for i in (0,1)],groups)
                   if all(g in components for g in groups) else unavailable(names,groups))
    save_json(folder/"held_results.json",dict(issue=seal["release_sha256"],nominee=nominee,ablation=ablation,
              site_range_floors=floors,groups=records,laboratories=labs))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("folder",type=Path);cli.add_argument("action",choices=("select","freeze","score"))
    args=cli.parse_args();{"select":select,"freeze":freeze,"score":score}[args.action](args.folder)

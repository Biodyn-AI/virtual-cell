"""Seal and review all radiation forecasts, with separate preparation and field uncertainty."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from scipy import ndimage
from repeat_p53_feedback import scales
from repeat_p53_irradiation import grid, study_groups
from repeat_p53_native_field import block_mean, match, read_frame, segment
from repeat_p53_score import validate_public
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz

PRIMARY=("harvard_july","harvard_november","darmstadt_p45_native")
SENSITIVITIES=("darmstadt_jentsch_15",*(f"darmstadt_konrath_{i}" for i in range(1,5)))
GROUPS=PRIMARY+SENSITIVITIES
NOMINEE="blend_oscillator_innovation_gradient_absolute"


def freeze(root):
    paths={p.name:digest(p) for p in root.glob("*.md")}
    paths["projections.json"]=digest(root/"projections.json")
    for group in GROUPS:
        packet=root/(group+"_early.npz");paths[packet.name]=digest(packet)
        with np.load(packet,allow_pickle=False) as early:ids=early["ids"]
        names=[];columns=[]
        for kind in ("conventional","ode","chronos2","chronos3"):
            public=kind.startswith("chronos")
            file=(root/"public" if public else root)/(group+"_"+kind+".npz")
            cert=file.with_suffix(".json")
            with np.load(file,allow_pickle=False) as bank:
                if not np.array_equal(bank["ids"],ids):raise ValueError(f"{group} {kind} forecast ID mismatch")
                receipt=json.loads(cert.read_text())
                if public:
                    validate_public(bank,ids)
                    if receipt["packet_sha256"]!=digest(packet) or receipt["output_sha256"]!=digest(file):
                        raise ValueError("Original public issue digest differs")
                elif receipt["packet"]!=digest(packet) or receipt["sha256"]!=digest(file):
                    raise ValueError("Frozen bank digest differs")
                labels=bank["names"].tolist()
                names.extend([kind+"/"+name for name in labels] if public else labels);columns.append(bank["values"])
            for p in (file,cert):paths[str(p.relative_to(root))]=digest(p)
        matrix=np.column_stack(columns)
        count=94 if "konrath" in group else 70
        if len(set(names))!=count or matrix.shape!=(len(ids),count) or not np.isfinite(matrix).all():
            raise ValueError(f"{group} is missing one or more registered competitors")
        output=root/(group+"_frozen.npz");save_npz(output,dict(ids=ids,names=np.array(names),values=matrix));paths[output.name]=digest(output)
    for name in ("darmstadt_p45_native_source.json","darmstadt_p45_native_tracking.npz"):
        paths[name]=digest(root/name)
    save_json(root/"issue_manifest.json",dict(files=paths,nominee=NOMINEE,primary=list(PRIMARY),sensitivities=list(SENSITIVITIES)))


def raw_target(root):
    directory=root.parent/"darmstadt";tracking=root/"darmstadt_p45_native_tracking.npz"
    for line in (directory/"p45_target_frames.sha256").read_text().splitlines():
        expected,name=line.split("  ",1)
        if digest(directory/name)!=expected:raise ValueError("Native later frame digest differs")
    with np.load(tracking,allow_pickle=False) as state:
        ids=state["all_ids"][state["eligible"]];assignment=state["assignment"][state["eligible"]];previous=state["centers"]
    for frame in range(74,82):
        coords,mask=segment(read_frame(directory,frame))
        active=np.flatnonzero(assignment>=0);links=match(previous,coords)
        assignment[active]=links[assignment[active]];previous=coords
    outcome=np.full(len(ids),np.nan);observed=assignment>=0
    if observed.any():
        native=block_mean(read_frame(directory,81,True))
        values=ndimage.mean(native,mask,np.arange(1,len(coords)+1))
        outcome[observed]=values[assignment[observed]]
    return ids,outcome


def summarize(names,nominee,by_group,raw,labels,bootstrap=None):
    average=by_group.mean(axis=0);n=names.index(nominee);peers=[i for i in range(len(names)) if i!=n]
    best=min(peers,key=lambda i:average[i])
    if bootstrap is None and len(by_group)>1:
        indices=(np.array(list(itertools.product(range(len(by_group)),repeat=len(by_group)))) if len(by_group)<=4
                 else np.random.default_rng(74).integers(len(by_group),size=(10000,len(by_group))))
        bootstrap=by_group[indices].mean(axis=1)
    def interval(x):return np.percentile(x,[2.5,97.5]).tolist()
    per_method={}
    for i,name in enumerate(names):
        per_method[name]=dict(normalized=float(average[i]),raw=float(raw[:,i].mean()),by_group=by_group[:,i].tolist(),
            raw_by_group=raw[:,i].tolist(),improvement_vs_nominee=float(average[n]-average[i]),
            paired_95_vs_nominee=None if bootstrap is None else interval(bootstrap[:,n]-bootstrap[:,i]))
    return dict(groups=[str(x) for x in labels],rank=1+int(sum(average<average[n])),strongest=names[best],
          normalized=float(average[n]),gain_over_strongest=float(average[best]-average[n]),
          reselected_95=None if bootstrap is None else interval(bootstrap[:,peers].min(axis=1)-bootstrap[:,n]),
          methods=per_method)


def unavailable(names,labels):
    return dict(groups=[str(x) for x in labels],rank=None,strongest=None,normalized=None,
          gain_over_strongest=None,reselected_95=None,status="unavailable because at least one original unit has no native outcomes",
          methods={name:dict(normalized=None,raw=None,by_group=[None]*len(labels),raw_by_group=[None]*len(labels),
               improvement_vs_nominee=None,paired_95_vs_nominee=None) for name in names})


def score(root):
    manifest=root/"issue_manifest.json";seal=json.loads((root/"issue_restore.json").read_text())
    if not seal.get("release_sha256") or seal["issue_manifest"]!=digest(manifest):raise ValueError("No restored full radiation bank")
    signed=json.loads(manifest.read_text())
    for name,expected in signed["files"].items():
        if digest(root/name)!=expected:raise ValueError(f"Sealed object changed: {name}")
    native={}
    for group,_,_,ids,measurements,clock in study_groups(root.parent):
        _,eligible=grid(measurements,clock)
        at=np.flatnonzero(np.isclose(clock,1200))
        if len(at)!=1:raise ValueError("No native measurement at 20 hours")
        native[group]=(ids[eligible],measurements[eligible,at[0]])
    native["darmstadt_p45_native"]=raw_target(root)
    groups={};group_means={};rosters={}
    for group in GROUPS:
        ids,y=native[group];observed=np.isfinite(y)
        with np.load(root/(group+"_frozen.npz"),allow_pickle=False) as bank, np.load(root/(group+"_early.npz"),allow_pickle=False) as early:
            if not np.array_equal(ids,bank["ids"]) or not np.array_equal(ids,early["ids"]):raise ValueError("Native ID mismatch")
            if len(set(early["cell"]))!=len(ids):raise ValueError("Repeated cell requires explicit nested averaging")
            fields=early["field"];levels=np.unique(fields)
            names=bank["names"].tolist()
            errors=abs(bank["values"][observed]-y[observed,None]);scaled=errors/scales(early["early"])[observed,None]
        mask=fields[observed]
        if set(mask)!=set(levels):
            groups[group]=unavailable(names,levels)
            groups[group].update(issued=len(ids),observed=int(observed.sum()),coverage={
              str(g):dict(issued=int(sum(fields==g)),observed=int(sum(observed&(fields==g)))) for g in levels})
            for i,g in enumerate(levels):
                active=mask==g
                if active.any():
                    for j,name in enumerate(names):
                        groups[group]["methods"][name]["by_group"][i]=float(scaled[active,j].mean())
                        groups[group]["methods"][name]["raw_by_group"][i]=float(errors[active,j].mean())
            rosters[group]=names
            save_npz(root/(group+"_outcomes.npz"),dict(ids=ids,target=y,observed=observed))
            continue
        grouped=np.stack([scaled[mask==g].mean(axis=0) for g in levels])
        unscaled=np.stack([errors[mask==g].mean(axis=0) for g in levels])
        groups[group]=summarize(names,NOMINEE,grouped,unscaled,levels)
        groups[group].update(issued=len(ids),observed=int(observed.sum()),coverage={
           str(g):dict(issued=int(sum(fields==g)),observed=int(sum(observed&(fields==g)))) for g in levels})
        if group=="darmstadt_p45_native":
            # This interval describes eligible, observed nuclei in this one preselected field.
            distribution=np.random.default_rng(74).integers(len(scaled),size=(4000,len(scaled)))
            conditional=np.stack([scaled[batch].mean(axis=1) for batch in np.array_split(distribution,20)]).reshape(-1,len(names))
            conditional_report=summarize(names,NOMINEE,grouped,unscaled,levels,conditional)
            groups[group]["within_field_cell_reselected_95"]=conditional_report["reselected_95"]
            groups[group]["within_field_cell_paired_95"]={n:v["paired_95_vs_nominee"] for n,v in conditional_report["methods"].items()}
        group_means[group]=(grouped.mean(axis=0),unscaled.mean(axis=0));rosters[group]=names
        save_npz(root/(group+"_outcomes.npz"),dict(ids=ids,target=y,observed=observed))
    comparisons={}
    for label,unit in (("harvard",PRIMARY[:2]),("darmstadt_raw",PRIMARY[2:]),("darmstadt_table",SENSITIVITIES[:1]),("darmstadt_recording_clock",SENSITIVITIES[1:])):
        names=rosters[unit[0]]
        if any(rosters[g]!=names for g in unit):raise ValueError("Receiving preparation rosters differ")
        if any(g not in group_means for g in unit):
            comparisons[label]=unavailable(names,unit)
            for i,g in enumerate(unit):
                if g in group_means:
                    for j,name in enumerate(names):
                        comparisons[label]["methods"][name]["by_group"][i]=float(group_means[g][0][j])
                        comparisons[label]["methods"][name]["raw_by_group"][i]=float(group_means[g][1][j])
        else:
            comparisons[label]=summarize(names,NOMINEE,*[np.stack([group_means[g][k] for g in unit]) for k in (0,1)],unit)
    save_json(root/"held_results.json",dict(nominee=NOMINEE,issue=digest(manifest),release=seal["release_sha256"],acquisitions=groups,comparisons=comparisons))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("root",type=Path);cli.add_argument("action",choices=("freeze","score"));args=cli.parse_args()
    (freeze if args.action=="freeze" else score)(args.root)

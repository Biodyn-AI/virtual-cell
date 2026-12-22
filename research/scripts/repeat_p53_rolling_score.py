"""Review separately frozen p53 mixtures against the entire unchanged comparator roster."""
import argparse
import json
from pathlib import Path
import numpy as np
from repeat_p53_feedback import scales
from repeat_p53_radiation_score import summarize,unavailable
from repeat_p53_rolling_issue import ROLLING_NAME
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json

SCOPES={"ncs":("independent",["minnesota_mcf7_20220524"]),
        "radiation_primary":("irradiation",["darmstadt_p45_native","harvard_july","harvard_november"]),
        "radiation_secondary":("irradiation",["darmstadt_jentsch_15",*(f"darmstadt_konrath_{i}" for i in range(1,5))]),
        "paired":("paired_irradiation",["darmstadt_p45_paired_pixels","darmstadt_p45_paired_table"])}


def report(root,scope):
    folder,groups=SCOPES[scope];panels=root/folder;base=root.parents[2]/"backups/2026-12-06-repeat-study"
    seal=json.loads((base/("p53_rolling_"+scope+"_recovery.json")).read_text());older=json.loads((panels/"held_results.json").read_text())
    out={};unit={};rosters={}
    for g in groups:
        source=panels/(g+"_rolling.npz");frozen=Path(seal["snapshot"])/"data"/folder/source.name
        if digest(source)!=digest(frozen):raise ValueError("Current and cold-restored rolling forecasts differ")
        with np.load(frozen,allow_pickle=False) as addition,np.load(panels/(g+"_frozen.npz"),allow_pickle=False) as original,np.load(panels/(g+"_early.npz"),allow_pickle=False) as x,np.load(panels/(g+"_outcomes.npz"),allow_pickle=False) as y:
            ids=x["ids"];masks=y["observed"];truth=y["target"]
            if not all(np.array_equal(ids,a["ids"]) for a in (addition,original,y)):raise ValueError("Native receiving identity changed")
            names=original["names"].tolist()+[ROLLING_NAME]
            values=np.column_stack([original["values"],addition["values"]]);native=abs(values[masks]-truth[masks,None])
            normalized=native/scales(x["early"])[masks,None];fields=x["field"];levels=np.unique(fields)
        observed_fields=fields[masks];rosters[g]=names
        if set(observed_fields)!=set(levels):
            out[g]=unavailable(names,levels);out[g].update(issued=len(ids),observed=int(sum(masks)));continue
        one=np.stack([normalized[observed_fields==s].mean(axis=0) for s in levels])
        raw=np.stack([native[observed_fields==s].mean(axis=0) for s in levels])
        out[g]=summarize(names,ROLLING_NAME,one,raw,levels);out[g].update(issued=len(ids),observed=int(sum(masks)))
        unit[g]=(one.mean(axis=0),raw.mean(axis=0))
        if scope in ("paired","radiation_primary") and len(levels)==1:
            sample=np.random.default_rng(74).integers(len(native),size=(4000,len(native)))
            boot=np.concatenate([normalized[part].mean(axis=1) for part in np.array_split(sample,20)])
            out[g]["cell_conditional_reselected_95"]=summarize(names,ROLLING_NAME,one,raw,levels,boot)["reselected_95"]
    combined={}
    if scope=="radiation_primary":
        chosen=["harvard_july","harvard_november"];names=rosters[chosen[0]]
        combined["harvard"]=(summarize(names,ROLLING_NAME,*[np.stack([unit[g][k] for g in chosen]) for k in (0,1)],chosen)
                            if all(g in unit for g in chosen) else unavailable(names,chosen))
    if scope=="radiation_secondary":
        chosen=groups[1:];names=rosters[chosen[0]]
        combined["darmstadt_recording_clock"]=(summarize(names,ROLLING_NAME,*[np.stack([unit[g][k] for g in chosen]) for k in (0,1)],chosen)
                            if all(g in unit for g in chosen) else unavailable(names,chosen))
    save_json(root/"shape_development"/("external_rolling_"+scope+".json"),dict(nominee=ROLLING_NAME,issue=seal["release_sha256"],
        original=older["release"],panels=out,combined=combined,freeze_timing=dict(original_issue_existed_at_cold_restore=seal["original_issue_exists"],
           original_results_existed_at_cold_restore=seal["original_results_exist"])))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("root",type=Path);cli.add_argument("scope",choices=SCOPES);a=cli.parse_args();report(a.root,a.scope)

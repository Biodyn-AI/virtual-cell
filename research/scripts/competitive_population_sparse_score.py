"""Audit native FDR and validate the TRAIN-only response-prevalence masks before any test scoring."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control, mannwhitneyu

from competitive_arc_reference import digest
from competitive_arc_reference_pds import Profiles, published
from competitive_crispri import dump,load
from competitive_de_rank_score import frame
from competitive_luan import assay,index
from competitive_luan_de import OriginalCounts
from competitive_luan_des import official_functions
from competitive_luan_float32 import candidates
from competitive_population_render import render_target,sample_cells
from competitive_population_score import aggregate,paired
from competitive_population_sparse import MULTIPLIERS,gate


def active(split,masks,joint,seal,decision):
    registered=load(seal)
    if digest(masks)!=registered["freeze_sha256"] or digest(joint)!=registered["joint_sha256"]:
        raise ValueError("Frozen source masks or signed25 parent changed")
    if split=="validation":return ["original","null",*MULTIPLIERS]
    selected=load(decision)
    if selected["masks_sha256"]!=registered["freeze_sha256"] or selected["selected"] not in MULTIPLIERS:
        raise ValueError("Original validation gate did not authorize a new test")
    return ["original","null",selected["selected"]]


def combine(split,joint,masks,parent,null,models):
    with np.load(joint) as j,np.load(masks) as keep,np.load(parent) as base,np.load(null) as untreated:
        targets=j[split+"_targets"].tolist();genes=j["genes"].tolist()
        for f,target_key in ((keep,split+"_targets"),(base,"targets"),(untreated,"targets")):
            if targets!=f[target_key].tolist() or genes!=f["genes"].tolist():raise ValueError("Population axes differ")
        count=j[split+"_counts"]
        if not np.array_equal(count,base["counts"]) or not np.array_equal(count,untreated["counts"]):
            raise ValueError("Unequal cell counts")
        unchanged=(untreated["p"],untreated["fc"],untreated["mean"])
        original=(base["p_signed25_empirical"],base["fc_signed25_empirical"],j[split+"_signed25"])
        sets={};mask={}
        for m in models:
            retained=(np.ones(original[0].shape,bool) if m=="original" else
                      np.zeros(original[0].shape,bool) if m=="null" else keep[split+"_"+m])
            mask[m]=retained
            sets[m]=tuple(np.where(retained,x,y) for x,y in zip(original,unchanged))
        return targets,genes,count,j["control"],original[2],mask,sets


def audit(split,joint,masks,seal,parent,null,ranges,patch,report,decision):
    names=active(split,masks,joint,seal,decision)
    targets,genes,counts,_,desired,mask,cells=combine(split,joint,masks,parent,null,names)
    checks={};near={};threshold={}
    needed={b:np.zeros(desired.shape,bool) for b in (False,True)}
    for i,m in enumerate(names):
        checks[m],near[m],threshold[m]=candidates(cells[m][0],37119+i)
        for b in needed:needed[b]|=checks[m]&(mask[m]==b)
    controls=OriginalCounts(ranges,"train",[],genes)
    draws=sample_cells(targets,counts,len(controls.labels),split)
    exact={b:np.full(desired.shape,np.nan) for b in needed}
    for start in range(0,len(genes),64):
        end=min(start+64,len(genes)); ref=controls.normalized(start,end,53912.)
        for changed,query in needed.items():
            for i,j in np.argwhere(query[:,start:end]):
                sampled=ref[j:j+1,draws[i]]
                if changed:
                    sampled=render_target(sampled,desired[i,start+j:start+j+1],"empirical")[0]
                pv=mannwhitneyu(sampled[0],ref[j],alternative="two-sided",use_continuity=True).pvalue
                exact[changed][i,start+j]=float(pv) if np.isfinite(pv) else 1.
    output={};stats={}
    for m in names:
        p=cells[m][0];before=false_discovery_control(p.ravel())<.05
        ii=np.flatnonzero(checks[m]);native=np.where(mask[m],exact[True],exact[False]).ravel()[ii]
        if not np.isfinite(native).all():raise ValueError("Missing audited p-value")
        p.ravel()[ii]=native
        after=false_discovery_control(p.ravel())<.05
        if np.any((after!=before)&~near[m].ravel()):raise ValueError("Unexpected distant FDR change")
        output["i_"+m]=ii;output["p_"+m]=native
        stats[m]=dict(checked=len(ii),boundary=int(near[m].sum()),changed=int((after!=before).sum()))
    np.savez_compressed(patch,**output);dump(report,stats)


def classification(predicted,measured):
    return {name:x.sum(axis=1) for name,x in (("tp",predicted&measured),("fp",predicted&~measured),
              ("fn",~predicted&measured),("tn",~predicted&~measured))}


def rates(counts,rows=None):
    n={k:np.asarray(v)[rows].sum(axis=-1) if rows is not None else np.sum(v) for k,v in counts.items()}
    def div(x,y):return x/np.maximum(1,y)
    return dict(precision=div(n["tp"],n["tp"]+n["fp"]),recall=div(n["tp"],n["tp"]+n["fn"]),
                specificity=div(n["tn"],n["tn"]+n["fp"]),call_rate=div(n["tp"]+n["fp"],sum(n.values())))


def score(split,joint,masks,seal,parent,null,patch,gold,means,source,decision,out,correction=None):
    names=active(split,masks,joint,seal,decision)
    targets,genes,_,control,_,mask,cells=combine(split,joint,masks,parent,null,names)
    truth_control,truth,_,_=assay(means,targets,genes)
    with np.load(gold) as observed:
        ix=np.ix_(index(observed["targets"],targets),index(observed["genes"],genes))
        measured_p=observed["p"] if split=="validation" else observed["p_real"]
        if correction:
            with np.load(correction) as native:measured_p.ravel()[native["i_real"]]=native["p_real"]
        measured_p=measured_p[ix];measured_fc=observed["fc" if split=="validation" else "fc_real"][ix]
    measured=false_discovery_control(measured_p.ravel()).reshape(measured_p.shape)<.05
    true_de=frame(measured_p,measured_fc,targets,genes);pds=published(source)
    per={};classification_counts={};summary={};paired_scores={}
    with np.load(patch) as native, official_functions(source) as (types,metric,operators):
        for name in names:
            p,fc,mean=cells[name]
            p.ravel()[native["i_"+name]]=native["p_"+name]
            de=frame(p,fc,targets,genes)
            predicted=de["fdr"].to_numpy().reshape(p.shape)<.05
            counts=classification(predicted,measured)
            classification_counts[name]={k:v.tolist() for k,v in counts.items()}
            ds=metric.de_overlap_metric(types.initialize_de_comparison(true_de,de),k=None,metric="overlap",
                                        fdr_threshold=.05,sort_by=types.DESortBy.ABS_FOLD_CHANGE)
            ranks=pds(Profiles(truth-truth_control,mean-control,targets,genes),metric="l1",exclude_target_gene=True)
            per[name]=dict(des=[ds[t] for t in targets],pds=[ranks[t] for t in targets],mae=abs(mean-truth).mean(axis=1).tolist())
            s={k:float(np.mean(v)) for k,v in per[name].items()}
            s["aggregate"]=float(aggregate(s,operators))
            s.update({k:float(v) for k,v in rates(counts).items()})
            s.update({k:int(v.sum()) for k,v in counts.items()})
            s["mean_retained"]=float(mask[name].mean());summary[name]=s;print(name,s,flush=True)
        rows=np.random.default_rng(29031).integers(len(targets),size=(5000,len(targets)))
        old=rates(classification_counts["original"],rows)
        for name in names:
            diff=paired(per[name],per["original"],rows,operators)
            for key,values in rates(classification_counts[name],rows).items():
                diff[key]=summary[name][key]-summary["original"][key]
                diff[key+"_interval"]=np.quantile(values-old[key],[.025,.975]).tolist()
            paired_scores[name]=diff
    if split=="validation":
        dump(decision,dict(selected=gate(summary),masks_sha256=digest(masks),
                 precision_reference=summary["original"]["precision"],aggregate_reference=summary["original"]["aggregate"],
                 selection_endpoint="maximize aggregate given higher precision and nondecreasing aggregate"))
    dump(out,dict(targets=targets,genes=len(genes),summary=summary,per_target=per,counts=classification_counts,
                  measured_calls=int(measured.sum()),paired_vs_original=paired_scores,decision=load(decision)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);sub=cli.add_subparsers(dest="stage",required=True)
    for name,keys in (("audit",("split","joint","masks","seal","parent","null","ranges","patch","report","decision")),
                      ("score",("split","joint","masks","seal","parent","null","patch","gold","means","source","decision","out"))):
        p=sub.add_parser(name)
        for k in keys:p.add_argument(k,type=str if k=="split" else Path)
        if name=="score":p.add_argument("--correction",type=Path)
    a=vars(cli.parse_args());{"audit":audit,"score":score}[a.pop("stage")](**a)

"""Study 679. Frozen ten-minute forecast versus one independent human acquisition."""
from pathlib import Path
import sys
import numpy as np

from scripts import systems_catalyst_score as trial
from scripts import systems_catalyst_transfer_preflight as prep
from scripts import systems_site_kinetics_score as old
from scripts.systems_site_kinetics_score import require, digest, verified


PREFLIGHT="e521afea29a83927e074b779748e8e02186160612d45e2f3e695c86a82ffd10c"
RUNS=[f"202106022_TIMS03_EVO03_PaSk_SA_HeLa_Phospho_100ug_{arm}_PhosphoLiDIA_S1-C{well}_1_{run}"
      for arm,well,run in [("EGF",10,25989),("EGF",4,25983),("EGF",7,25986),
                           ("untreat",12,25991),("untreat",3,25982),("untreat",6,25985)]]
SETS=("main","hek","unseen")
OMIT=[f"omit{i}" for i in range(1,7)]
RECHECK={k+".direct" for k in SETS}


def validate(a,graph):
    n=len(graph["accession"])
    keys=[f"{p}_{s}{i}" for p,s,i in zip(graph["accession"],graph["residue"],graph["position"],strict=True)]
    require(a["channel"].tolist()==keys and len(set(keys))==n and a["run_order"].tolist()==RUNS and
            np.array_equal(a["minutes"],[10]) and np.array_equal(a["site1"],np.arange(n)) and
            np.array_equal(a["site2"],-np.ones(n,int)) and
            np.array_equal(a["gene"],graph["genes"][graph["substrate_gene"]]),"Assay identity mismatch")
    x=a["intensities"]
    require(x.shape==(6,n) and not np.isinf(x).any() and not (x<=0).any(),"Invalid run intensities")
    counts=np.isfinite(x).reshape(2,3,n).sum(1)
    direct=(counts>=2).all(0)
    strict=(counts==3).all(0)
    require(a["complete"].dtype==bool and np.array_equal(direct,a["complete"]) and
            np.array_equal(counts[0],a["n_egf"]) and np.array_equal(counts[1],a["n_water"]) and
            direct.any(),"Assay eligibility mismatch")
    logs=np.log2(x)
    def contrast(z,take):
        delta=np.full((n,1),np.nan)
        delta[take,0]=np.nanmean(z[:3,take],0)-np.nanmean(z[3:,take],0)
        return delta
    average=contrast(logs,direct)
    pooled=np.full_like(average,np.nan)
    pooled[direct,0]=np.log2(np.nanmean(x[:3,direct],0)/np.nanmean(x[3:,direct],0))
    limited=contrast(logs,strict)
    centered=np.full_like(average,np.nan)
    if strict.any():
        centered=contrast(logs-np.median(logs[:,strict],axis=1,keepdims=True),direct)
    runs=[]
    for j in range(6):
        subset=logs.copy()
        subset[j]=np.nan
        runs.append(contrast(subset,strict))
    gap=0.
    for key,v in dict(log2fc=average,strict=limited,pooled=pooled,centered=centered,
                      by_run=np.stack(runs)).items():
        require(v.shape==a[key].shape and a[key].dtype==np.float64,"Invalid "+key)
        np.testing.assert_allclose(v,a[key],rtol=0.,atol=1.e-12)
        gap=max(gap,float(np.max(abs(v-a[key]),where=np.isfinite(v),initial=0.)))
    return gap


def panels(a,support,catalytic):
    summary=dict(direct=a["log2fc"],strict=a["strict"],pooled=a["pooled"],
                 centered=a["centered"],equal=a["log2fc"],**dict(zip(OMIT,a["by_run"],strict=True)))
    out={}
    for tag,group in zip(SETS,(np.ones_like(support),support,~support)):
        for analysis,y in summary.items():
            out[tag+"."+analysis]=y,group&np.isfinite(y[:,0]),analysis=="equal"
    for name,present in catalytic.items():
        out["main."+name]=a["log2fc"],a["complete"]&present,False
        out["main.without_"+name]=a["log2fc"],a["complete"]&~present,False
    return out


def decisions(rows):
    records={}
    for membership in SETS:
        checks={}
        for comparison in ("field","without_enzyme","shuffled_enzymes","shuffled_prior"):
            selected=[r for r in rows if r["comparison"]==comparison]
            direct=[r for r in selected if r["panel"]==membership+".direct"]
            runs=[r for r in selected if r["panel"] in [membership+"."+name for name in OMIT]]
            checks[comparison]=bool(len(direct)==2 or (comparison!="field" and len(direct)==1))
            checks[comparison]&=all(r[k] is not None and r[k]>0 for r in direct
                                     for k in ("lower_97_5","min_drop"))
            checks[comparison]&=len(runs)==6 and all(r["gain"]>0 for r in runs)
        checks["enzyme"]=checks["without_enzyme"] and checks["shuffled_enzymes"]
        records[membership]=checks
    return records


def inputs(base,reference):
    verified(base/"2026-12-18-systems-catalyst-transfer/plan.md",prep.PLAN)
    saved=trial.receipt(base/"2026-12-18-systems-catalyst-transfer/preflight.json",PREFLIGHT)
    info,x,support,graph,status=prep.inspect(base)
    require(saved==info,"Different predictors or code after registration")
    folder=base/"2026-12-18-systems-hela-site/score_only"
    r=trial.receipt(folder/"reference.json",reference)
    require(r["study"]==675 and r["graph"]==old.GRAPH and r["prediction"]==prep.LOCK and
            r["plan"]==prep.ASSAY and r["assessment"]==prep.PLAN,"Reference not attached to forecast")
    a=trial.packet(folder,r,"HeLa.npz")
    gap=validate(a,graph)
    sections=panels(a,support,old.catalytic(a,graph,status))
    require(len(sections)==41,"Incomplete panel list")
    return info,a,x[:,:,None],sections,gap


def assess(base,dest,reference):
    old.resources()
    paths=[Path(__file__),old.ROOT/"tests/test_systems_catalyst_transfer_score.py"]
    pins={str(p.name):digest(p) for p in paths}
    info,a,p,sections,gap=inputs(base,reference)
    labels=info["methods"]
    names,spec,parts=trial.field(labels)
    dest.mkdir(mode=0o700)
    summary,controls,coverage=[],[],[]
    details=dict(HeLa=dict(names=names,parts=parts,labels=labels))
    old.table(dest/"main.direct.csv",old.profiles(a,p,a["complete"],labels))
    for label in sorted(sections,key=lambda tag:tag not in RECHECK):
        y,take,equal=sections[label]
        selected=a["intensities"][:,take]
        coverage.append(dict(panel=label,sites=int(take.sum()),substrates=len(set(a["gene"][take])),
                             missing=int(np.isnan(selected).sum()),
                             **{f"observed_{i+1}":int(np.isfinite(row).sum()) for i,row in enumerate(selected)}))
        log={}
        details[label]=log
        if not take.any():
            log["empty"]=True
            continue
        for draws in (16384,65536):
            if draws==65536 and (label not in RECHECK or not favorable):
                break
            old.resources()
            filename=f"{label}.{draws}.json.gz"
            print(filename,flush=True)
            old.evaluate(dest/filename,a,y,p,take,equal,names,spec,parts,draws)
            log[str(draws)]=filename
            body=old.read_output(dest/filename)
            summary.extend(trial.short(label,body,parts))
            controls.extend(trial.short(label,body,labels[1:]))
            row=body["comparisons"]["field"]
            favorable=row["gain"]>0
            if label in RECHECK:
                print(label,body["summary"],{k:row[k] for k in
                    ("winner","loss","rival_loss","gain","lower_97_5","upper_97_5")},flush=True)
            del body
    old.table(dest/"coverage.csv",coverage)
    old.table(dest/"controls.csv",controls)
    old.table(dest/"summary.csv",summary)
    old.save(dest/"index.json",details)
    old.save(dest/"decisions.json",decisions(summary+controls))
    for path in paths:
        verified(path,pins[path.name])
    for key,pin in info["code"].items():
        verified(old.ROOT/key,pin)
    files={p.name:digest(p) for p in sorted(dest.iterdir())}
    old.save(dest/"assessment.json",dict(study=679,plan=prep.PLAN,forecast=prep.LOCK,
             reference=reference,preflight=PREFLIGHT,assay_plan=prep.ASSAY,
             code=pins,files=files,target_gap=gap))
    print(digest(dest/"assessment.json"),flush=True)


if __name__=="__main__":
    assess(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])

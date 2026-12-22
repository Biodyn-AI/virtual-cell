"""Study 676. Feng-only assessment of the acute HEK-conditioned phosphosite model."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_site_kinetics_score as old
from scripts.systems_site_kinetics_score import ROOT, digest, verified, require


PLAN="f94af4be9ff1f49cf486b724b8bf116af8c35b6c2c4877aa0edb5cee5c142328"
ISSUE="fc4caf93f2015f4f2a35573f962fcdd3e8f5520d8bfeeb6e8b4ede86802af100"
BOUNDARY="cdf0e5ca3f1da2de9d129103f79baad929c935638d6796f68e797a5e1af44a8d"
PARENT="51f18f3a97e281118a980380f91bd6c3745cd1da076c54ed774ad6007bf2fee8"
REFERENCE="cf8d2433f2f75b6d76bbf246e1f3728bd680ecd7c7ddf8dc62a1c3d6163ddc23"
PRIOR="98515b9a3c765dc2e0c90674233b98173ad7ce58703cd98db75e82a895ef253b"
NEW=("catalyst without_common without_residue without_enzyme without_substrate without_site "
     "local_only shuffled_enzymes writers_only wrong_eraser no_native original_medium zero_medium "
     "fast_sites slow_sites more_error less_error shuffled_prior global_median global_mean "
     "substrate_mean residue_median direct_zero direct_residue direct_native mixed_native").split()
MAIN={"Feng60":194,"Feng19":555}
SETS=("main","hek","unseen")
RECHECK={f"{k}.{s}.direct" for k in MAIN for s in SETS}
CODE=("scripts/systems_catalyst_score.py","tests/test_systems_catalyst_score.py",
      "scripts/systems_site_kinetics_score.py","src/vhcell/systems_field.py",
      "src/vhcell/systems_comparison.py")


def partition(spec,boundary):
    groups=old.groups(spec,{0})
    groups.update(old=[],new=[],cross=[])
    for k in groups["field"]:
        i,j,_=spec[k]
        kind="old" if i>=boundary else ("new" if j<boundary else "cross")
        groups[kind].append(k)
    return groups


def field(labels):
    require(len(labels)==62 and labels[:len(NEW)]==NEW,"Incorrect nominee or new roster")
    names,spec=old.build_field(labels)
    groups=partition(spec,len(NEW))
    require(len(names)==5735 and not set(names)&set(groups) and
            [len(m) for m in groups.values()]==[61,5490,183,5551,1926,925,2700],"Wrong groups")
    return names,spec,groups


def check_support(seen,valid):
    require(valid.dtype==seen.dtype==bool and valid.shape==(8,len(seen)) and
            np.array_equal(seen,valid.any(0)),"Source coverage changed")


def project(assay,minutes,pred):
    require(np.array_equal(minutes,[0,2,4,8,10,12]) and np.array_equal(assay["minutes"],[2,4,8,12])
            and (assay["site2"]==-1).all(),"Feng clocks or site alignment changed")
    use=np.array([0,1,2,3,5])
    return old.project(assay,minutes[use],pred[:,use])


def slices(panel,a,strata,support):
    sections=old.panels(panel,a,strata)
    supported=support[a["site1"]]
    for kind in ("direct","matched","corrected","r1","r2","corrected_r1","corrected_r2","equal"):
        y,mask,equal=sections["main."+kind]
        sections["hek."+kind]=y,mask&supported,equal
        sections["unseen."+kind]=y,mask&~supported,equal
    return sections


def passes(direct,runs,repeat=True):
    return bool(len(runs)==2 and (len(direct)==2 or (not repeat and len(direct)==1)) and
                all(x.get(k) is not None and x[k]>0 for x in direct for k in ("lower_97_5","min_drop"))
                and all(r["gain"]>0 for r in runs))


def receipt(path,pin):
    return json.loads(verified(path,pin).read_bytes())


def packet(folder,record,key):
    with np.load(verified(folder/key,record["files"][key]),allow_pickle=False) as archive:
        return dict(archive)


def load(base,pin):
    folder=lambda key:base/("2026-12-18-systems-"+key)/"issued"
    verified(ROOT/"docs/repeat_systems_catalyst_test_plan.md",PLAN)
    verified(folder("catalyst-test").parent/"plan.md",PLAN)
    verified(ROOT/"docs/repeat_systems_catalyst_plan.md",ISSUE)
    verified(ROOT/"docs/repeat_systems_catalyst_boundary.md",BOUNDARY)
    run=folder("catalyst")
    lock=receipt(run/"issued.json",pin)
    require(lock["study"]==674 and lock["nominee"]=="catalyst" and lock["parent"]==PARENT
            and lock["prior"]==PRIOR and lock["plan"]==ISSUE
            and lock["boundary"]==BOUNDARY and lock["graph"]==old.GRAPH
            and lock["classes"]==old.DESIGN and lock["runs"]["precision"]["difference"]<=1.e-5
            and set(lock["files"])=={"Feng.npz","latent.npz"},"Wrong forecast or calibration")
    verified(run/"latent.npz",lock["files"]["latent.npz"])
    previous=receipt(folder("site-kinetics")/"issued.json",PARENT)
    historical=packet(folder("site-kinetics"),previous,"Feng.npz")
    design=receipt(folder("site-reference")/"issued.json",old.DESIGN)
    verified(ROOT/"docs/systems_site_reference_plan.md",design["plan"])
    c=packet(folder("site-reference"),design,"classes.npz")
    graph=packet(folder("phosphosites"),receipt(folder("phosphosites")/"issued.json",old.GRAPH),
                 "graph.npz")
    require(all(np.array_equal(graph[k],c[k]) for k in ("site","operation","enzyme_gene","enzyme_accession"))
            and np.isin(c["compatibility"],[-1,0,1]).all(),"Changed EC annotations")
    prior=receipt(folder("site-prior")/"issued.json",lock["prior"])
    verified(ROOT/"docs/repeat_systems_site_prior_plan.md",prior["plan"])
    require(prior["study"]==673 and prior["graph_receipt"]==old.GRAPH,"Wrong prior")
    source=packet(folder("site-prior"),prior,"prior.npz")
    f=packet(run,lock,"Feng.npz")
    pred=f["predictions"]
    labels=lock["methods"]
    for key in ("accession","residue","position","substrate_gene"):
        for record in (f,source) if key=="substrate_gene" else (f,source,historical):
            np.testing.assert_array_equal(graph[key],record[key])
    check_support(f["source_support"],source["valid"])
    require(np.array_equal(source["valid"],np.isfinite(source["log2fc"]))
            and np.array_equal(source["minutes"],[1,2,3,5,7,9,12,15])
            and lock["source_sites"]==int(f["source_support"].sum())
            and lock["source_records"]==int(source["valid"].sum()),"Source enrollment mismatch")
    require(labels==f["names"].tolist()==NEW+historical["names"].tolist()
            and historical["names"].tolist()==previous["methods"]
            and pred.shape==(62,6,4937) and pred.dtype==np.float64 and np.isfinite(pred).all()
            and np.array_equal(f["minutes"],[0,2,4,8,10,12]) and not pred[:,0].any()
            and np.array_equal(historical["minutes"],[0,2,4,8,12]) and not pred[labels.index("zero")].any(),
            "Invalid forecast packet")
    np.testing.assert_allclose(pred[len(NEW):,[0,1,2,3,5]],historical["predictions"],rtol=0.,atol=1.e-12)
    field(labels)
    # This assessment has no need for the other laboratory or a ten-minute measurement.
    scores=folder("site-reference").parent/"score_only"
    ref=receipt(scores/"reference.json",REFERENCE)
    require(ref["study"]==656 and ref["forecast"]==PARENT and ref["design"]==old.DESIGN,
            "Wrong historical assay")
    inputs={}
    for panel,n in MAIN.items():
        name=panel+".npz"
        a=packet(scores,ref,name)
        old.validate(a,packet(folder("site-reference"),design,name),2)
        require(np.array_equal(graph["genes"][graph["substrate_gene"][a["site1"]]],a["gene"]),
                "Changed substrate")
        p=project(a,f["minutes"],pred)
        sections=slices(panel,a,old.catalytic(a,graph,c["compatibility"]),f["source_support"])
        require(len(sections)==55 and sections["main.direct"][1].sum()==n,"Wrong historical panel")
        inputs[panel]=(a,p,sections)
    return lock,inputs


def short(label,body,keys):
    for k in keys:
        row=body["comparisons"][k].copy()
        gains=row.pop("omissions")
        yield dict(panel=label,**body["summary"],**{k:v for k,v in row.items() if k!="draws"},
                   min_drop=min(gains) if gains else None,max_drop=max(gains) if gains else None,
                   positive=sum(g>0 for g in gains),direction=body["direction"][0])


def decisions(summary):
    out={}
    for panel in MAIN:
        for label in SETS:
            prefix=panel+"."+label+"."
            groups={}
            for comparison in ("field","without_enzyme","shuffled_enzymes","shuffled_prior"):
                rows=[r for r in summary if r["comparison"]==comparison]
                direct=[r for r in rows if r["panel"]==prefix+"direct"]
                runs=[r for r in rows if r["panel"] in (prefix+"r1",prefix+"r2")]
                # Only the full-field point triggers a second draw count.
                groups[comparison]=passes(direct,runs,repeat=comparison=="field")
            groups["enzyme"]=groups["without_enzyme"] and groups["shuffled_enzymes"]
            out[prefix[:-1]]=groups
    return out


def assess(base,dest,pin):
    old.resources()
    sources={k:digest(ROOT/k) for k in CODE}
    lock,inputs=load(base,pin)
    labels=lock["methods"]
    names,spec,parts=field(labels)
    dest.mkdir(mode=0o700)
    summary,controls,coverage=[],[],[]
    details=dict(Feng=dict(names=names,parts=parts,labels=labels))
    cache={}
    jobs=[]
    for panel,(a,p,sections) in inputs.items():
        old.table(dest/(panel+".main.direct.csv"),old.profiles(a,p,sections["main.direct"][1],labels))
        coverage.append(dict(panel=panel,roster=len(p[0]),complete=int(a["complete"].sum()),
                             missing=int((~a["finite"]).sum()),prior_gene=int(a["prior_gene"].sum()),
                             complete_corrected=int(np.isfinite(a["corrected"]).all(1).sum())))
        for tag,(y,take,equal) in sections.items():
            jobs.append((panel+"."+tag,panel,y,take,equal))
    for label,panel,y,take,equal in sorted(jobs,key=lambda t:t[0] not in RECHECK):
        a,p,_=inputs[panel]
        log={}
        details[label]=log
        if not take.any():
            log["empty"]=True
            continue
        key=(panel,tuple(np.flatnonzero(take)),equal,sha256(y[take].tobytes()).hexdigest())
        for draws in (16384,65536):
            if draws==65536 and (label not in RECHECK or not favorable):
                break
            if (key,draws) not in cache:
                old.resources()
                filename=f"{label}.{draws}.json.gz"
                print(filename,flush=True)
                old.evaluate(dest/filename,a,y,p,take,equal,names,spec,parts,draws)
                cache[key,draws]=filename
            filename=cache[key,draws]
            log[str(draws)]=filename
            body=old.read_output(dest/filename)
            summary.extend(short(label,body,parts))
            controls.extend(short(label,body,labels[1:]))
            row=body["comparisons"]["field"]
            favorable=row["gain"]>0
            if label in RECHECK:
                print(label,draws,{k:row[k] for k in ("loss","rival_loss","winner","gain","lower_97_5",
                                                       "upper_97_5")},flush=True)
            del body
    old.table(dest/"coverage.csv",coverage)
    old.table(dest/"summary.csv",summary)
    old.table(dest/"controls.csv",controls)
    old.save(dest/"index.json",details)
    old.save(dest/"decisions.json",decisions(summary+controls))
    for name,p in sources.items():
        verified(ROOT/name,p)
    files={p.name:digest(p) for p in sorted(dest.iterdir())}
    old.save(dest/"assessment.json",dict(study=676,plan=PLAN,forecast=pin,parent=PARENT,prior=lock["prior"],
                                       reference=REFERENCE,design=old.DESIGN,code=sources,files=files))
    print(digest(dest/"assessment.json"),flush=True)


if __name__=="__main__":
    assess(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])

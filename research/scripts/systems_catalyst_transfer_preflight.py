"""Study 679. Verify the complete minute-10 forecast field before assay access."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

from scripts import systems_catalyst_score as trial
from scripts.systems_site_kinetics_score import (GRAPH,DESIGN,ROOT,digest,verified,require,
                                                resources,save)


PLAN="5519fdf670af1fc654c022098d683dd40b09df8a1413b22c38a7d0bac6850d3c"
ASSAY="287780976ebdbe1aa33aa2c24fe7f2dcf6ab8be5d0c3fa9f4a7e99b8120acd65"
LOCK="ff5bd95c94fa2a9d72d1276ad28017ca7ad56227c65f563283dcc2b80dd2268b"
MATRIX="b6b96316b1e789a56d8cb024501d0b52b8f576e632f8b3df789c480ec95d5c53"


def at_ten(minutes,matrix):
    require(np.array_equal(minutes,[0,2,4,8,10,12]) and matrix.ndim==3 and matrix.shape[1]==6
            and np.isfinite(matrix).all(),"Missing or inconsistent forecast clocks")
    return matrix[:,4]


def duplicates(x,labels):
    return [[label]+[labels[k] for k in range(j+1,len(labels)) if np.array_equal(x[j],x[k])]
            for j,label in enumerate(labels)
            if not any(np.array_equal(z,x[j]) for z in x[:j])
            and any(np.array_equal(z,x[j]) for z in x[j+1:])]


def inspect(base):
    # No evaluation panel, response, detection mask or measurement file is a dependency.
    verified(ROOT/"docs/repeat_systems_catalyst_transfer_plan.md",PLAN)
    verified(ROOT/"docs/repeat_systems_hela_site_plan.md",ASSAY)
    verified(ROOT/"docs/repeat_systems_catalyst_plan.md",trial.ISSUE)
    verified(ROOT/"docs/repeat_systems_catalyst_boundary.md",trial.BOUNDARY)
    def folder(s):
        return base/("2026-12-18-systems-"+s)/"issued"
    lock=trial.receipt(folder("catalyst")/"issued.json",LOCK)
    parent=trial.receipt(folder("site-kinetics")/"issued.json",trial.PARENT)
    prior=trial.receipt(folder("site-prior")/"issued.json",trial.PRIOR)
    design=trial.receipt(folder("site-reference")/"issued.json",DESIGN)
    sites=trial.receipt(folder("phosphosites")/"issued.json",GRAPH)
    require(lock["study"]==674 and lock["plan"]==trial.ISSUE and lock["boundary"]==trial.BOUNDARY
            and lock["nominee"]=="catalyst" and lock["parent"]==trial.PARENT and lock["prior"]==trial.PRIOR
            and lock["graph"]==GRAPH and lock["classes"]==DESIGN and lock["files"]["Feng.npz"]==MATRIX
            and lock["methods"]==trial.NEW+parent["methods"],"Changed model, methods or sources")
    forecast=trial.packet(folder("catalyst"),lock,"Feng.npz")
    graph=trial.packet(folder("phosphosites"),sites,"graph.npz")
    classes=trial.packet(folder("site-reference"),design,"classes.npz")
    require(all(np.array_equal(graph[k],classes[k]) for k in ("site","enzyme_gene","enzyme_accession","operation"))
            and np.isin(classes["compatibility"],[-1,0,1]).all(),"Altered catalytic classes")
    with np.load(verified(folder("site-prior")/"prior.npz",prior["files"]["prior.npz"])) as source:
        for key in ("accession","residue","position","substrate_gene"):
            np.testing.assert_array_equal(source[key],graph[key])
            np.testing.assert_array_equal(forecast[key],graph[key])
        trial.check_support(forecast["source_support"],source["valid"])
        np.testing.assert_array_equal(source["minutes"],[1,2,3,5,7,9,12,15])
    labels=forecast["names"].tolist()
    names,spec,groups=trial.field(labels)
    x=at_ten(forecast["minutes"],forecast["predictions"])
    keys=set(zip(graph["accession"],graph["residue"],graph["position"],strict=True))
    require(labels==lock["methods"] and x.dtype==np.float64 and x.shape==(62,4937)
            and len(keys)==4937 and not x[labels.index("zero")].any() and not forecast["predictions"][:,0].any()
            and int(forecast["source_support"].sum())==lock["source_sites"],"Incorrect forecast packet")
    report=dict(study=679,forecast=LOCK,matrix=MATRIX,plan=PLAN,assay_plan=ASSAY,
                source=trial.PRIOR,minutes=[10],sites=len(keys),supported=lock["source_sites"],
                projected_sha256=sha256(x.tobytes()).hexdigest(),methods=labels,forecasts=len(names),
                group_counts={k:len(v) for k,v in groups.items()},identical=duplicates(x,labels),
                graph=GRAPH,classes=DESIGN,
                code={k:digest(ROOT/k) for k in (*trial.CODE,"scripts/systems_catalyst_transfer_preflight.py",
                                "tests/test_systems_catalyst_transfer_preflight.py")})
    return report,x,forecast["source_support"],graph,classes["compatibility"]


if __name__=="__main__":
    resources()
    report,*_=inspect(Path(sys.argv[1]))
    out=Path(sys.argv[2])
    save(out,report)
    print(digest(out),report["group_counts"],report["identical"])

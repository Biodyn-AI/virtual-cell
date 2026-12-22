"""Issue 691 estimates separately per program after the historical 668 replay gate."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import numpy as np
from scipy import sparse
from scripts import systems_reliability_issue as prior
from scripts import systems_renewal_issue as parent
from scripts.systems_promoters_issue import digest, REPO, resources
from vhcell.systems_assembly import forecasts, membership
from vhcell.systems_reliability import posterior
from vhcell.systems_renewal import infer

PLAN="ce49eac4af5b763f9db93b5dfe65a7cbfe31d57baea5cffc2755fde4c0270add"
HISTORICAL="fb1590c5c4ef74ff653a20d0d317e017467c17e360f29ad7bd92ddeeb83e3344"
EARLIER="d438ff65760e31e97bc41ca3275f26ec3f3c6d5d4172860bccabf07817381647"
RNA={**prior.RNA,"Amsterdam":("3fdd0b68a552b5102eb7cbdd0287608e7e57a69bf471e0c7f29ed0be5b595506",
                              "d4c8135ec175c22ed43b37be306c597a5d523ab08894b0030ca7da3538beaec1",19221)}
CODE=(*prior.CODE,"src/vhcell/systems_assembly.py","scripts/systems_assembly_issue.py",
      "tests/test_systems_assembly.py","tests/test_systems_assembly_issue.py")


def sources(root,program):
    if program not in RNA:
        raise ValueError("Unregistered site")
    model=root/"2026-12-18-systems-assembly"
    old=model/"earlier"/"predict"/program
    # Request the full graph path set. No other site's RNA or assay is read.
    paths=prior.sources(root,"Turku")
    panel={"Amsterdam":"amsterdam","Turku":"turku"}.get(program,"tgfb-reference")
    inputs=root/("2026-12-18-systems-"+panel)/"inputs"
    paths.update(rna=inputs/(program+".npz"),design=inputs/(program+".json"),
                 previous=model/"previous.json",earlier=old/"protein.npz",
                 earlier_receipt=old/"issued.json",plan=model/"plan.md")
    return paths


def protect(paths,target):
    guard=parent.protected(paths,target)
    def audit(event,args):
        if event=="socket.connect":
            raise PermissionError("No online inputs")
        guard(event,args)
    return audit


def shared_rna(paths,atlas,meta,graph,rna,known):
    """Reconstruct the original chromosome-excluded RNA expectation."""
    layers=[]
    for name in parent.LAYERS:
        if digest(paths[name])!=atlas["files"][name+".npz"]:
            raise ValueError("Different context graph")
        mat=sparse.load_npz(paths[name]).tocsr()
        use={"pathways":meta["pathway_use"],"gpr":meta["gpr_use"],
             "transcription":mat.getnnz(0)>0}[name]
        layers.append(mat[:,use].tocsr())
    return infer(rna,meta["chromosome"],(*layers,graph),known)["shared"]


def issue(root,program):
    paths=sources(root,program)
    out=root/"2026-12-18-systems-assembly"/"predict"/program
    if out.exists():
        raise FileExistsError(out)
    sys.addaudithook(protect(paths,out))
    resources()
    code={k:digest(REPO/k) for k in CODE}
    pins={k:digest(p) for k,p in paths.items()}
    for key in paths.keys() & parent.rates.INPUTS.keys():
        if pins[key]!=parent.rates.INPUTS[key]:
            raise ValueError("Invalid reference")
    lock=parent.authenticate(paths["previous"],EARLIER)
    if (lock["plan"]!=PLAN or lock["replay"]!=HISTORICAL or pins["plan"]!=PLAN or
            digest(REPO/"docs/repeat_systems_assembly_plan.md")!=PLAN):
        raise ValueError("Registration mismatch")
    now=lock["forecasts"][program]
    before=parent.authenticate(paths["earlier_receipt"],now["issue"])
    if (before["program"]!=program or before["plan"]!=prior.PLAN or
            before["files"]["protein.npz"]!=pins["earlier"] or now["forecasts"]!=pins["earlier"]
            or before["valid"]!=now["rna"] or now["response"]!=pins["rna"] or
            any(before["inputs"][k]!=pins[k] for k in pins.keys() & before["inputs"].keys())
            or any(code[k]!=v for k,v in before["code"].items())):
        raise ValueError("Unverified earlier method")
    doc=parent.authenticate(paths["design"],RNA[program][0])
    if doc["files"]!={program+".npz":RNA[program][1]} or pins["rna"]!=RNA[program][1]:
        raise ValueError("Input RNA changed")
    atlas=parent.authenticate(paths["atlas/issued/issued.json"],parent.ATLAS)
    for pin,key in [(parent.STABILITY,"stability"),(prior.CLOCK,"protein-clocks"),
                    (prior.REFERENCE,"reference")]:
        receipt=paths["ref_receipt" if key=="reference" else key+"_receipt"]
        entry=parent.authenticate(receipt,pin)
        if entry["files"][paths[key].name]!=pins[key]:
            raise ValueError("Corrupt annotation")
    with np.load(paths["atlas/issued/metadata.npz"]) as meta:
        genes=meta["genes"]
        with np.load(paths["rna"]) as raw,np.load(paths["reference"]) as f:
            y=parent.read_rna(raw,genes)
            ref=prior.references(f,genes)[:,0]
        valid=np.isfinite(y)
        if valid.sum()!=RNA[program][2]:
            raise ValueError("Unexpected coverage")
        c,_,q,_,copies=parent.rates.biology(paths,genes)
        known=copies>0
        complexes=json.loads(paths["complexes.json"].read_bytes())
        graph=parent.rates.partners(genes,valid,complexes)
        sets=membership(genes,valid,complexes)
        clocks={}
        for key,tag,base in [("stability","rna",240.),("protein-clocks","protein",1440.)]:
            with np.load(paths[key]) as f:
                np.testing.assert_array_equal(f["genes"],genes)
                np.testing.assert_array_equal(f["native_min"],meta[tag+"_half_min"])
                clocks[tag]=parent.clock(f["native_min"],f[tag+"_half_min"],base)
        resources()
        u=shared_rna(paths,atlas,meta,graph,y,known)
    post=posterior(y,u,known,ref)
    w=float(np.sqrt(post["quality"]))
    if w!=before["info"]["weight"] or post["errors"]!=before["info"]["errors"]:
        raise ValueError("Noise assumptions differed from study 668")
    with np.load(paths["earlier"]) as previous:
        older=prior.estimates(previous,genes,valid,193)
        np.testing.assert_array_equal(post["mean"],previous["posterior_mean"])
        np.testing.assert_array_equal(post["variance"],previous["posterior_variance"])
    print("Replayed chromosome exclusions and posterior",program,flush=True)
    bank,info,parts=forecasts(y,u,known,post["mean"],post["errors"],w,replace(c,**clocks),
                               c.rna,q,sets,graph,wait=resources)
    bank.update(older)
    predictions=parent.packet(bank,valid)
    if len(bank)!=209 or any(digest(k)!=pins[s] for s,k in paths.items()) or any(
            digest(REPO/k)!=v for k,v in code.items()):
        raise ValueError("Changed inputs or incomplete competition")
    out.mkdir(parents=True)
    target=out/"protein.npz"
    with target.open("xb") as f:
        np.savez_compressed(f,genes=genes,minutes=[1440],valid=valid,names=list(bank),
                            predictions=predictions,components=parts,shared=u)
    record=dict(study=691,plan=PLAN,program=program,stage="predict",nominee="assembly",
                inputs=pins,code=code,info=info,methods=list(bank),valid=int(valid.sum()),
                files={target.name:digest(target)})
    with (out/"issued.json").open("x") as f:
        print(json.dumps(record,indent=2,allow_nan=False),file=f)
    print(program,len(bank),info["max_gap"],digest(out/"issued.json"),flush=True)


if __name__=="__main__":
    issue(Path(sys.argv[1]),sys.argv[2])

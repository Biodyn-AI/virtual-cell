"""907. Post hoc limits for attenuating the two signed incidence adjustments."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_incidence as model
from scripts import systems_division_renewal as base
from scripts import systems_division_trajectories as earlier

SCORE="3450380c53bf90b4d487aeca2dd8ef576c6f09068ed75c19a283a996e91432fe"
VERIFIED="d88e0b7fce778cf7ce0c4bc16a87222ff297939fcd6b596fe58b28bfb3f41d8c"


def bound(p,change,y,w,groups):
    _,index=np.unique(groups,return_inverse=True)
    a=np.bincount(index,weights=w*(y-p)*change)
    b=np.bincount(index,weights=w*change**2)
    amount=np.clip(np.divide(a,b,out=np.zeros_like(a),where=b>0),0.,1.)
    gain=amount@(2*a-amount*b)
    err=p+change*amount[index]-y
    grad=np.bincount(index,weights=w*err*change)
    assert abs(amount-np.clip(amount-grad,0,1)).max()<1.e-12
    loss=w@(err**2)
    assert abs(w@((y-p)**2)-loss-gain)<1.e-12
    return dict(loss=loss,gain=gain,groups=len(a),scale=amount[0] if len(a)==1 else None,
                zero=int(sum(amount==0)),one=int(sum(amount==1)))


def analyze(panel,groups,p,y,w,other):
    stock=panel["comparisons"]["history896"]["brier"]
    out={}
    for key,q in other.items():
        delta=q-p
        assert abs(w@((q-y)**2)-(panel["nominee"] if key=="incidence" else
                                   panel["comparisons"][key]["brier"]))<1.e-12
        summary={k:bound(p,delta,y,w,g) for k,g in groups.items()}
        for entry in summary.values():
            entry["excess_vs_history896"]=entry["loss"]-stock
        assert all(summary["image"]["loss"]<=r["loss"]+1.e-12<=summary["common"]["loss"]+2.e-12
                   for r in summary.values())
        alignment=2*w@(delta*(y-p))
        penalty=w@(delta**2)
        projected=p-y
        assert abs(w@(projected**2)-w@((q-y)**2)-alignment+penalty)<1.e-12
        out[key]=dict(alignment=alignment,penalty=penalty,bounds=summary)
    return dict(anchor=w@((p-y)**2),leader=stock,directions=out)


def run(pin):
    root=model.HOME
    for path,sha in base.manifest(root/"diagnostic.sha256",pin).items():
        stored=base.checked(root/path,sha)
        parent="tests" if stored.name.startswith("test_") else ("docs" if stored.suffix==".md" else "scripts")
        base.checked(Path(parent)/stored.name,sha)
    score=json.loads(base.checked(root/"assessment/scores.json",SCORE).read_text())
    assert json.loads(base.checked(root/"verification.json",VERIFIED).read_text())["scores"]==SCORE
    model.freeze(score["lock"])
    issued=json.loads(base.checked(root/"issued/issued.json",score["issued"]).read_text())
    old=base.manifest(base.HOME/"SHA256SUMS",earlier.PRIOR)
    panels={}
    for site in base.SITES:
        item=f"assessment/{site}.npz"
        with np.load(base.checked(base.HOME/item,old[item])) as history:
            f,h,lag=(history[k] for k in ("field","hour","lag"))
            p=history["p"][:,history["names"].tolist().index("rank_legacy")]
        packet=base.load(base.checked(root/f"issued/{site}.npz",issued["sites"][site]["file"]))
        np.testing.assert_equal(packet["field"],f)
        np.testing.assert_equal(packet["hour"],h)
        panels[site]={}
        for mask,take in [("all",np.ones(len(lag),bool)),("resolved",lag>=0)]:
            panel=score["panels"][site][mask]
            _,idx,size=np.unique(f[take],return_inverse=True,return_counts=True)
            w=1./(len(size)*size[idx])
            y=(lag[take]>0).astype(float)
            assert abs(w@((p[take]-y)**2)-panel["comparisons"]["rank_legacy"]["brier"])<1.e-12
            options={k:packet["pred"][take,model.NAMES.index(k)] for k in ("incidence","inc_direct")}
            groups=dict(common=np.zeros(len(y)),clock=h[take],recording=idx,image=100*idx+h[take])
            summary=analyze(panel,groups,p[take],y,w,options)
            panels[site][mask]=summary
            print(site,mask,summary,flush=True)
    dest=root/"diagnostic.json"
    with dest.open("x") as stream:
        print(json.dumps(dict(study=907,post_hoc=True,assessment=SCORE,verification=VERIFIED,
                              lock=pin,panels=panels),indent=2,allow_nan=False),file=stream)
    print("Diagnostic",base.digest(dest))


if __name__=="__main__":
    run(*sys.argv[1:])

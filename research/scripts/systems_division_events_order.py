"""890 supplement. Decompose a fixed historical gap by rank and issued probabilities."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_events as e
from scripts import systems_division_events_score as s
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as old

SCORE="f5fde77afd9540a74395944094b4b22978498cb21319f39910ddf0c5a675db95"
REPLAY="c716e74dbfc8e195c03da2d945fcc5ea8c4c71bf26e2d9fdfeca0ee115fb8be0"


def image(y,score,levels):
    """Expected total squared loss and fractional top tenth count, exact ties."""
    idx=np.argsort(-score)
    start=np.r_[0,np.flatnonzero(np.diff(score[idx]))+1]
    widths=np.diff(np.r_[start,len(idx)])
    count=np.add.reduceat(y[idx],start)
    probs=np.sort(levels)[::-1]
    mixed=count@(np.add.reduceat(probs,start)/widths)
    hits=count@np.clip((len(y)/10-start)/widths,0,1)
    # Independent formula from each positive's exact rank interval.
    separate=credit=0.
    for value in score[y>0]:
        lo=int(np.sum(score>value))
        hi=int(np.sum(score>=value))
        separate+=probs[lo:hi].mean()
        credit+=max(0,min(1,(len(y)/10-lo)/(hi-lo)))
    assert abs(mixed-separate)<1.e-10 and abs(hits-credit)<1.e-10
    return float(y.sum()+probs@probs-2*mixed),float(hits)


def partition(f,h,y,p,q):
    units,idx,n=np.unique(f,return_inverse=True,return_counts=True)
    order=np.lexsort((h,f))
    starts=(np.diff(f[order])!=0)|(np.diff(h[order])!=0)
    losses=np.zeros((len(units),4))
    hits=np.zeros((len(units),2))
    for rows in np.split(order,np.flatnonzero(starts)+1):
        k=idx[rows[0]]
        for j,(rank,levels) in enumerate([(p,p),(q,p),(p,q),(q,q)]):
            loss,top=image(y[rows],rank[rows],levels[rows])
            losses[k,j]+=loss
            if j in (0,3):
                hits[k,j//3]+=top
    a,b0,c,d=(losses/n[:,None]).T
    rank=.5*((b0-a)+(d-c))
    spread=.5*((c-a)+(d-b0))
    np.testing.assert_allclose(rank+spread,d-a,rtol=0,atol=1.e-14)
    draws,mass=old.draws(len(n))
    empty=np.ones(len(n))
    def summarize(gap,denom=empty):
        den=draws@denom
        omit=denom.sum()-denom
        valid=omit>0
        deleted=(gap.sum()-gap)[valid]/omit[valid]
        return dict(gain=gap.sum()/denom.sum(),undefined=int(mass[den<=0].sum()),
                    bounds=old.limits((draws@gap)/den,mass) if np.all(den>0) else None,
                    omission=[deleted.min(),deleted.max()] if len(deleted) else None)
    events=np.bincount(idx,weights=y)
    capture=summarize(hits[:,0]-hits[:,1],events)
    capture.update(ours=hits[:,0].sum()/events.sum(),rival=hits[:,1].sum()/events.sum(),
                   splits=int(events.sum()))
    return dict(order=summarize(rank),distribution=summarize(spread),total=summarize(d-a),
                capture=capture,losses=[float(values.mean()) for values in (a,b0,c,d)])


def run(pin):
    for rel,sha in b.manifest(e.HOME/"order.sha256",pin).items():
        stored=b.checked(e.HOME/rel,sha)
        folder="tests" if stored.name.startswith("test_") else ("docs" if stored.suffix==".md" else "scripts")
        b.checked(Path(folder)/stored.name,sha)
    score=json.loads(b.checked(s.OUT/"scores.json",SCORE).read_text())
    e.freeze(score["lock"])
    assert json.loads(b.checked(e.HOME/"verification.json",REPLAY).read_text())["scores"]==SCORE
    issued=json.loads(b.checked(e.HOME/"issued/issued.json",score["issued"]).read_text())
    panels={}
    for site in b.SITES:
        f,h,lag,names,p,ours,_=s.source(site,issued)
        panels[site]={}
        for mask,use in [("all",np.ones(len(f),bool)),("resolved",lag>=0)]:
            info=score["panels"][site][mask]
            ref=info["comparisons"]["history884"]
            q=np.mean([p[use,names.index(k)] for k in ref["winner"].split("+")],axis=0)
            out=partition(f[use],h[use],(lag[use]>0).astype(float),ours[use],q)
            out["fixed"]=ref["winner"]
            np.testing.assert_allclose([out["losses"][0],out["losses"][3],out["total"]["gain"]],
                                       [info["nominee"],ref["brier"],ref["gain"]],rtol=0,atol=1.e-12)
            panels[site][mask]=out
            print(site,mask,out["order"]["gain"],out["distribution"]["gain"],out["capture"],flush=True)
        del p
    path=e.HOME/"order.json"
    with path.open("x") as stream:
        print(json.dumps(dict(study=890,supplement=True,scores=SCORE,replay=REPLAY,lock=pin,
                              panels=panels),indent=2,allow_nan=False),file=stream)
    print("Order diagnostic",b.digest(path),flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])

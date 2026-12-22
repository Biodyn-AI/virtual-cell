"""884 audit addendum. Preserve all registered scores, also report one duplicate removed."""
import json
import sys
import numpy as np
from scripts import systems_division_trajectories as a
from scripts import systems_division_trajectories_verify as v
from scripts import systems_division_trajectories_score as s
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_verify as ref

ALIAS="pose_consensus+pose_trees"


def tied(saved,info):
    candidate=saved["candidate"]
    delta=saved["loss"].mean(0)-candidate.mean()
    i=list(saved["labels"]).index(ALIAS)
    assert np.max(np.abs(saved["loss"][:,i]-candidate))<1.e-14
    assert np.flatnonzero(abs(delta)<1.e-14).tolist()==[i]
    assert info["rank"]==1+int((delta<0).sum()) and info["ties"]==int((delta==0).sum())
    return i,1+int((delta < -1.e-14).sum())


def diagnostic(mask,f,h,lag,names,p,ours,saved,i,rank):
    # A loss of two cannot win any minimization of valid Brier scores.
    assert saved["loss"].max()<=1
    limited=saved["loss"].copy()
    limited[:,i]=2.
    labels,info=s.compare(names,limited,saved["candidate"],saved["chance"])
    assert info["rank"]==rank and not info["ties"]
    _,own,chance,loss,*_=ref.records(f,h,lag,p,ours,mask)
    loss[:,i]=2.
    keys,w,freq,values=v.tables(loss,chance,names,labels)
    result={}
    for name in ("full","local"):
        row=info["comparisons"][name]
        rival=values[:,keys.index(name)]
        gain=rival-w@own
        n=len(own)
        assert row["winner"]!=ALIAS
        check=np.testing.assert_allclose
        check([gain[0],rival[0],100*gain[0]/rival[0]],[row["gain"],row["brier"],row["pct"]],
              rtol=0,atol=1.e-9)
        check([gain[1:n+1].min(),gain[1:n+1].max()],row["omission"],rtol=0,atol=1.e-12)
        sampled=rival[n+1:]
        assert row["undefined"]==int(freq[sampled<=0].sum())
        for key in ("absolute","relative"):
            if key=="relative" and (sampled<=0).any():
                assert row[key] is None
                continue
            delta=gain[n+1:] if key=="absolute" else 100*gain[n+1:]/sampled
            for tag,bounds in ref.intervals(np.repeat(delta,freq)).items():
                check(bounds,row[key][tag],rtol=0,atol=1.e-8)
        result[name]=row
    return result


def verify(pin,addendum):
    for rel,sha in b.manifest(a.HOME/"addendum.sha256",addendum).items():
        item=b.checked(a.HOME/rel,sha)
        folder="docs" if item.suffix==".md" else ("tests" if item.name.startswith("test_") else "scripts")
        b.checked(a.Path(folder)/item.name,sha)
    score=json.loads(ref.pinned(s.OUT/"scores.json",pin).read_text())
    a.freeze(score["lock"])
    issued=json.loads(ref.pinned(a.HOME/"issued/issued.json",score["issued"]).read_text())
    assert issued["lock"]==score["lock"]
    old=b.manifest(b.HOME/"SHA256SUMS",a.PRIOR)
    records=[]
    for site in ("Clemson20","Granada","Clemson10"):
        packet=b.load(ref.pinned(a.HOME/f"issued/{site}.npz",issued["sites"][site]["file"]))
        path=f"assessment/{site}.npz"
        historical=b.load(ref.pinned(b.HOME/path,old[path]))
        for k in ("field","hour"):
            np.testing.assert_array_equal(packet[k],historical[k])
        names=historical["names"].tolist()+["renewal"]+packet["names"].tolist()[:-1]
        p=np.c_[historical["p"],historical["nominee"],packet["pred"][:,:-1]]
        ours=packet["pred"][:,-1]
        prior=p[:,[names.index(k) for k in ("stage_no_lineage","vector_raw","blend_local","rank_legacy")]]
        np.testing.assert_allclose(prior.mean(1),packet["pred"][:,0],rtol=0,atol=1.e-14)
        np.testing.assert_array_equal(ours,.5*(p[:,names.index("pose_consensus")]+p[:,names.index("pose_trees")]))
        for mask in ("all","resolved"):
            file=f"{site}_{mask}.npz"
            saved=b.load(ref.pinned(s.OUT/file,score["files"][file]))
            info=score["panels"][site][mask]
            i,rank=tied(saved,info)
            args=(mask,historical["field"],historical["hour"],historical["lag"],names,p,ours,saved)
            # Strict floating ranks were checked above. Replay tests the shared ordinal.
            check=v.replay(*args,dict(info,rank=rank,ties=0))
            check.update(site=site,registered_rank=info["rank"],exact_ties=info["ties"],aliases=1)
            print(check,flush=True)
            check["excluding_duplicate"]=diagnostic(*args,i,rank)
            records.append(check)
        del historical,p,saved,args
    both=[score["panels"][site]["all"]["comparisons"] for site in ("Clemson20","Granada")]
    def clears(item):
        return min(item["absolute"]["99375"][0],item["omission"][0])>0
    assignment=all(t["assignment"]["absolute"]["975"][0]>0 for t in both)
    assert score["passed"]==(assignment and all(clears(t["full"]) for t in both))
    for name in a.NAMES[:-1]:
        assert score["component_checks"][name]==all(t[name]["absolute"]["975"][0]>0 for t in both)
    diagnostic_pass=assignment and all(clears(records[i]["excluding_duplicate"]["full"]) for i in [0,2])
    path=a.HOME/"verification.json"
    with path.open("x") as stream:
        print(json.dumps(dict(study=884,scores=pin,addendum=addendum,records=records,decisions=True,
                              alias=ALIAS,diagnostic_pass=diagnostic_pass),indent=2),file=stream)
    print("Verified",b.digest(path),flush=True)


if __name__=="__main__":
    verify(*sys.argv[1:])

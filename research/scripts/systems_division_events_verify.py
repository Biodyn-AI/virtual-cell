"""890. Replay the historical field, masked scoring and event attribution."""
import json
import sys
import numpy as np
from scripts import systems_division_events as a
from scripts import systems_division_trajectories as prev
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_verify as ref


def tables(loss,assignment,names,labels):
    sources={"pooled_shared","pooled_flat","pooled_recent","blend_flat","blend_recent",
             "pooled_boost","blend_boost","shared_motion"}
    sources.update(names[names.index("unrestricted_age"):names.index("truncated_age")+1])
    local=[i for i,k in enumerate(labels) if not sources.intersection(k.split("+"))]
    additions=set(names[names.index("renewal")+1:])
    previous=[i for i,k in enumerate(labels) if not additions.intersection(k.split("+"))
              and not k.endswith("+renewal")]
    earlier=[i for i in previous if not set(b.NAMES).intersection(labels[i].split("+"))]
    new=set(a.NAMES)
    geom=[i for i,k in enumerate(labels) if not new.intersection(k.split("+"))
          and not k.endswith("+pose_pulse")]
    assert (len(local),len(previous),len(earlier),len(geom))==(20503,21737,20503,23221)
    n=len(loss)
    if n==275:
        sample=np.random.default_rng(876).multinomial(n,np.full(n,1/n),16384)/n
        freq=np.ones(len(sample),int)
    else:
        sample,freq=ref.exact_counts(n)
    w=np.vstack((np.full(n,1/n),(1-np.eye(n))/(n-1),sample))
    keys=names+["full","singles","original","public","history395","history876","history884","local","assignment"]
    values=np.empty((len(w),len(keys)))
    for start in range(0,len(w),256):
        take=slice(start,start+256)
        weighted=(loss.T@w[take].T).T
        values[take]=np.column_stack([weighted[:,:221],weighted.min(1),weighted[:,:221].min(1),
            weighted[:,:26].min(1),weighted[:,24:26].min(1),weighted[:,earlier].min(1),
            weighted[:,previous].min(1),weighted[:,geom].min(1),weighted[:,local].min(1),w[take]@assignment])
    return keys,w,freq,values


def decomposition(info,f,h,lag,birth,rate,ours,rival,idx,count):
    weights=1./(len(count)*count[idx])
    y=lag>0
    delta=weights*(rival-ours)*(rival+ours-2*y)
    part=info["breakdown"]
    errors=[abs(part["total"]-delta.sum())]
    for name,row in part["cases"].items():
        subset=y&(birth==(name=="known")) if name in ["known","unknown"] else (
            y&(np.ceil(2*lag/rate)==int(name[-1])))
        assert int(subset.sum())==row["rows"]
        errors.append(abs(row["gain"]-delta[subset].sum()))
        for key,z in (("ours",ours),("rival",rival)):
            if subset.any():
                errors.append(abs(row[key]-weights[subset]@z[subset]/weights[subset].sum()))
            else:
                assert row[key] is None
    _,image=np.unique(np.c_[f,h],axis=0,return_inverse=True)
    total=np.bincount(image)
    def score(p):
        truth=np.bincount(image,weights=y)/total
        predicted=np.bincount(image,weights=p)/total
        mean=weights@((predicted-truth)[image]**2)
        random=weights@(p**2+y*(1-2*predicted[image]))
        return mean,random
    old,shuffled_old=score(rival)
    new,shuffled_new=score(ours)
    expected=shuffled_old-shuffled_new
    return max(*errors,abs(part["mean"]-old+new),abs(part["spread"]-expected+old-new),
               abs(part["assignment"]-delta.sum()+expected))


def replay(mask,f,h,lag,names,p,ours,saved,info,birth,rate):
    units,own,chance,loss,rows,idx,count=ref.records(f,h,lag,p,ours,mask)
    n=len(units)
    assert (len(rows),n,int((lag[rows]>0).sum()),int((lag[rows]<0).sum()))==(
        info["n"],info["units"],info["events"],info["interruptions"])
    labels=names+[u+"+"+v for i,u in enumerate(names) for v in names[i+1:]]
    np.testing.assert_array_equal(labels,saved["labels"])
    np.testing.assert_array_equal(units,saved["units"])
    record=max(float(abs(saved[k]-arr).max()) for k,arr in
               [("loss",loss),("candidate",own),("chance",chance)])
    assert record<2.e-12 and len(labels)==info["rivals"]
    rank=1+int(np.count_nonzero(loss.mean(0)<own.mean()-1.e-14))
    assert rank==info["rank"] and not info["ties"]
    keys,w,freq,vals=tables(loss,chance,names,labels)
    assert int(freq.sum())==info["draws"] and set(keys)==set(info["comparisons"])
    largest=abs(float(own.mean()-info["nominee"]))
    for col,name in enumerate(keys):
        item=info["comparisons"][name]
        rival=vals[:,col]
        gain=rival-w@own
        delta=[abs(item["brier"]-rival[0]),abs(item["gain"]-gain[0]),
               abs(item["pct"]-100*gain[0]/rival[0]),
               abs(item["omission"][0]-min(gain[1:n+1])),abs(item["omission"][1]-max(gain[1:n+1]))]
        if name!="assignment":
            delta.append(abs(loss[:,labels.index(item["winner"])].mean()-rival[0]))
        boot=rival[n+1:]
        assert int(freq[boot<=0].sum())==item["undefined"]
        for key in ("absolute","relative"):
            if key=="relative" and (boot<=0).any():
                assert item[key] is None
                continue
            draws=gain[n+1:] if key=="absolute" else 100*gain[n+1:]/boot
            if n<=7:
                draws=np.repeat(draws,freq)
            for tag,bounds in ref.intervals(draws).items():
                delta.append(float(abs(bounds-item[key][tag]).max()))
        largest=max(largest,*delta)
    for name,parts in info["components"].items():
        winner=info["comparisons"][name]["winner"]
        rival=np.mean([p[rows,names.index(k)] for k in winner.split("+")],axis=0)
        gain=(rival-ours[rows])*(rival+ours[rows]-2*(lag[rows]>0))/(n*count[idx])
        for tag,status in [("event",lag[rows]>0),("negative",lag[rows]==0),("interrupted",lag[rows]<0)]:
            largest=max(largest,abs(float(gain[status].sum()-parts[tag])))
    leader=info["comparisons"]["history884"]["winner"]
    chosen=np.mean([p[rows,names.index(k)] for k in leader.split("+")],axis=0)
    largest=max(largest,float(decomposition(info,f[rows],h[rows],lag[rows],birth[rows],rate,ours[rows],
                                          chosen,idx,count)))
    assert largest<1.e-8
    return dict(mask=mask,points=len(labels)+1,contrasts=len(keys),rank=rank,
                max_recording_error=record,max_numeric_error=largest)


def verify(pin):
    folder=a.HOME/"assessment"
    score=json.loads(ref.pinned(folder/"scores.json",pin).read_text())
    a.freeze(score["lock"])
    issued=json.loads(ref.pinned(a.HOME/"issued/issued.json",score["issued"]).read_text())
    assert issued["lock"]==score["lock"]
    old=b.manifest(b.HOME/"SHA256SUMS",prev.PRIOR)
    records=[]
    for site in ("Clemson20","Granada","Clemson10"):
        entry=issued["sites"][site]
        packet=b.load(ref.pinned(a.HOME/f"issued/{site}.npz",entry["file"]))
        geometry=a.previous(f"issued/{site}.npz")
        path=f"assessment/{site}.npz"
        historical=b.load(ref.pinned(b.HOME/path,old[path]))
        for k in ("field","hour"):
            np.testing.assert_array_equal(packet[k],historical[k])
        np.testing.assert_array_equal(packet["key"],geometry["key"])
        source=json.loads(b.previous("inputs.json").read_text())["panels"]["history_"+site]["inputs"]
        q=f"2026-12-14-division-live-history/{site}/query.npz"
        x=b.load(ref.pinned(b.BASE/q,source[q]))["x"]
        np.testing.assert_array_equal(x[:,2],packet["birth"])
        names=historical["names"].tolist()+["renewal"]+geometry["names"].tolist()+packet["names"].tolist()[:-1]
        p=np.c_[historical["p"],historical["nominee"],geometry["pred"],packet["pred"][:,:-1]]
        ours=packet["pred"][:,-1]
        events=entry["events"][0]
        q=geometry["pred"][:,0].clip(1.e-5,1-1.e-5)
        for j,k in enumerate([5,3,4]):
            y=packet["heads"][j,:,2:].sum(1)
            raw=(events*y+16*events/entry["pilot"])/(16+events)
            np.testing.assert_allclose(raw,packet["pred"][:,j],rtol=0,atol=1.e-12)
            r=raw.clip(1.e-5,1-1.e-5)
            odd=np.sqrt(q*r/((1-q)*(1-r)))
            np.testing.assert_allclose(odd/(1+odd),packet["pred"][:,k],rtol=0,atol=1.e-12)
        for mask in ("all","resolved"):
            file=f"{site}_{mask}.npz"
            saved=b.load(ref.pinned(folder/file,score["files"][file]))
            check=replay(mask,historical["field"],historical["hour"],historical["lag"],names,p,ours,
                         saved,score["panels"][site][mask],packet["birth"],2 if site=="Granada" else 4)
            check["site"]=site
            records.append(check)
            print(check,flush=True)
        del historical,p,saved
    both=[score["panels"][s]["all"]["comparisons"] for s in ("Clemson20","Granada")]
    assert score["passed"]==all(t["full"]["absolute"]["99375"][0]>0 and t["full"]["omission"][0]>0
                               and t["assignment"]["absolute"]["975"][0]>0 for t in both)
    for name in (*a.NAMES[:-1],"pose_consensus"):
        assert score["component_checks"][name]==all(t[name]["absolute"]["975"][0]>0 for t in both)
    path=a.HOME/"verification.json"
    with path.open("x") as stream:
        print(json.dumps(dict(study=890,scores=pin,records=records,decisions=True),indent=2),file=stream)
    print("Verified",b.digest(path),flush=True)


if __name__=="__main__":
    verify(*sys.argv[1:])

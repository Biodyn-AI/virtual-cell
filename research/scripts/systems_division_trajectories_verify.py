"""884. Replay both masks with pairwise distances, dynamic resampling and quantiles."""
import json
import sys
import numpy as np
from scripts import systems_division_trajectories as a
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
    assert (len(local),len(previous),len(earlier))==(19306,21737,20503)
    n=len(loss)
    if n==275:
        sample=np.random.default_rng(876).multinomial(n,np.full(n,1/n),16384)/n
        freq=np.ones(len(sample),int)
    else:
        sample,freq=ref.exact_counts(n)
    w=np.vstack((np.full(n,1/n),(1-np.eye(n))/(n-1),sample))
    keys=names+["full","singles","original","public","history395","history876","local","assignment"]
    values=np.empty((len(w),len(keys)))
    for start in range(0,len(w),256):
        take=slice(start,start+256)
        weighted=(loss.T@w[take].T).T
        values[take]=np.column_stack([weighted[:,:215],weighted.min(1),weighted[:,:215].min(1),
            weighted[:,:26].min(1),weighted[:,24:26].min(1),weighted[:,earlier].min(1),
            weighted[:,previous].min(1),weighted[:,local].min(1),w[take]@assignment])
    return keys,w,freq,values


def replay(mask,f,h,lag,names,p,ours,saved,info):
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
    assert largest<1.e-8
    return dict(mask=mask,points=len(labels)+1,contrasts=len(keys),rank=rank,
                max_recording_error=record,max_numeric_error=largest)


def verify(pin):
    folder=a.HOME/"assessment"
    score=json.loads(ref.pinned(folder/"scores.json",pin).read_text())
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
        np.testing.assert_allclose(ours,.5*(prior.mean(1)+packet["pred"][:,1]),rtol=0,atol=1.e-14)
        for mask in ("all","resolved"):
            file=f"{site}_{mask}.npz"
            saved=b.load(ref.pinned(folder/file,score["files"][file]))
            check=replay(mask,historical["field"],historical["hour"],historical["lag"],names,p,ours,
                         saved,score["panels"][site][mask])
            check["site"]=site
            records.append(check)
            print(check,flush=True)
        del historical,p,saved
    both=[score["panels"][s]["all"]["comparisons"] for s in ("Clemson20","Granada")]
    assert score["passed"]==all(t["full"]["absolute"]["99375"][0]>0 and t["full"]["omission"][0]>0
                               and t["assignment"]["absolute"]["975"][0]>0 for t in both)
    for name in a.NAMES[:-1]:
        assert score["component_checks"][name]==all(t[name]["absolute"]["975"][0]>0 for t in both)
    path=a.HOME/"verification.json"
    with path.open("x") as stream:
        print(json.dumps(dict(study=884,scores=pin,records=records,decisions=True),indent=2),file=stream)
    print("Verified",b.digest(path),flush=True)


if __name__=="__main__":
    verify(*sys.argv[1:])

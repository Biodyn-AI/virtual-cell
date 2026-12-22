"""896. Recording replay, independent alert counts and forward calibration checks."""
import json
import sys
import numpy as np
from scripts import systems_division_calibration as a
from scripts import systems_division_events as e
from scripts import systems_division_events_verify as prior
from scripts import systems_division_trajectories as prev
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_verify as ref


def tables(loss,assignment,names,labels):
    sources={"pooled_shared","pooled_flat","pooled_recent","blend_flat","blend_recent",
             "pooled_boost","blend_boost","shared_motion"}
    sources.update(names[names.index("unrestricted_age"):names.index("truncated_age")+1])
    local=[i for i,k in enumerate(labels) if not sources.intersection(k.split("+"))]
    def field(nominee):
        later=set(names[names.index(nominee)+1:])
        return [i for i,k in enumerate(labels) if not later.intersection(k.split("+"))
                and not k.endswith("+"+nominee)]
    previous=field("renewal")
    earlier=[i for i in previous if not set(b.NAMES).intersection(labels[i].split("+"))]
    geom,event=field("pose_pulse"),field("event_survival")
    assert (len(local),len(previous),len(earlier),len(geom),len(event))==(22155,21737,20503,23221,24532)
    n=len(loss)
    if n==275:
        sample=np.random.default_rng(876).multinomial(n,np.full(n,1/n),16384)/n
        freq=np.ones(len(sample),int)
    else:
        sample,freq=ref.exact_counts(n)
    w=np.vstack((np.full(n,1/n),(1-np.eye(n))/(n-1),sample))
    keys=names+["full","singles","original","public","history395","history876","history884","history890",
                "local","assignment"]
    values=np.empty((len(w),len(keys)))
    for start in range(0,len(w),256):
        take=slice(start,start+256)
        weighted=(loss.T@w[take].T).T
        values[take]=np.column_stack([weighted[:,:229],weighted.min(1),weighted[:,:229].min(1),
            weighted[:,:26].min(1),weighted[:,24:26].min(1),weighted[:,earlier].min(1),
            weighted[:,previous].min(1),weighted[:,geom].min(1),weighted[:,event].min(1),
            weighted[:,local].min(1),w[take]@assignment])
    return keys,w,freq,values


def workload(review,rows,idx,count,f,h,lag,p,names,ours,leader,w,freq):
    """Independently count integer alerts and reconstruct utility from TP and FP."""
    y=lag[rows]>0
    n=len(count)
    bank=np.empty((n,len(names)))
    for j in range(n):
        pos=rows[(idx==j)&y]
        neg=rows[(idx==j)&~y]
        tp=np.count_nonzero(p[pos]>=.1,axis=0)
        fp=np.count_nonzero(p[neg]>=.1,axis=0)
        bank[j]=(9*tp-fp)*1000/(9*count[j])
    def check(z,item):
        selected=np.flatnonzero(z>=.1)
        matched=selected[y[selected]]
        assert item["alerts"]==len(selected) and item["found"]==len(matched)
        assert item["false"]==len(selected)-len(matched) and item["missed"]==int(y.sum())-len(matched)
        assert item["precision"]==(len(matched)/len(selected) if len(selected) else None)
        tp=np.bincount(idx[matched],minlength=n)
        hits=np.bincount(idx[selected],minlength=n)
        benefit=(10*tp-hits)*1000/(9*count)
        assert abs(benefit.mean()-item["benefit"])<1.e-9
        return w@benefit
    own=check(ours[rows],review["ours"])
    for key,item in review["controls"].items():
        if key=="none":
            q=np.zeros(len(y))
        elif key=="all":
            q=np.ones(len(y))
        elif key=="historical":
            q=leader
        else:
            q=p[rows,names.index(item.get("winner",key))]
        values=check(q,item)
        if key=="singles":
            values=(w@bank).max(1)
            assert abs(values[0]-item["benefit"])<1.e-9
        delta=own-values
        assert abs(item["gain"]-delta[0])<1.e-9
        np.testing.assert_allclose(item["omission"],[delta[1:n+1].min(),delta[1:n+1].max()],atol=1.e-9)
        for tag,pair in ref.intervals(np.repeat(delta[n+1:],freq)).items():
            np.testing.assert_allclose(item["intervals"][tag],pair,atol=1.e-9,rtol=0)
    # Each positive contributes its mean over the possible ordered positions.
    _,image=np.unique(np.c_[f[rows],h[rows]],axis=0,return_inverse=True)
    order=np.argsort(image)
    groups=np.split(order,np.flatnonzero(np.diff(image[order]))+1)
    scores=[ours[rows],leader]
    means=[]
    capture=[]
    for j,k in ((0,0),(1,0),(0,1),(1,1)):
        mixed=np.zeros(len(y))
        detected=0.
        for group in groups:
            rated=scores[j][group]
            ordered=np.sort(scores[k][group])[::-1]
            for r in group[y[group]]:
                lower=int((rated>scores[j][r]).sum())
                upper=int((rated>=scores[j][r]).sum())
                mixed[r]=ordered[lower:upper].mean()
                detected+=np.clip((len(group)/10-lower)/(upper-lower),0,1)
        cost=scores[k]**2+y*(1-2*mixed)
        means.append((np.bincount(idx,weights=cost)/count).mean())
        if j==k:
            capture.append(detected/y.sum())
    summary=review["partition"]
    np.testing.assert_allclose(summary["losses"],means,atol=1.e-12,rtol=0)
    np.testing.assert_allclose([summary["capture"][key] for key in ["ours","rival"]],capture,
                               atol=1.e-12,rtol=0)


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
    leader=info["comparisons"]["history890"]["winner"]
    chosen=np.mean([p[rows,names.index(k)] for k in leader.split("+")],axis=0)
    largest=max(largest,float(prior.decomposition(info,f[rows],h[rows],lag[rows],birth[rows],rate,ours[rows],
                                          chosen,idx,count)))
    workload(info["review"],rows,idx,count,f,h,lag,p,names,ours,chosen,w,freq)
    assert largest<1.e-8
    return dict(mask=mask,points=len(labels)+1,contrasts=len(keys),rank=rank,
                max_recording_error=record,max_numeric_error=largest)


def refit_check(site,entry,packet):
    forward=b.load(ref.pinned(a.HOME/f"issued/{site}_forward.npz",entry["forward"]))
    x,f,lag,z,key=b.inputs(site)
    use=x[:,0]>=24
    n=len(forward["calibration"])
    equal=np.testing.assert_array_equal
    equal(forward["hour"],x[use,0])
    equal(forward["field"],f[use])
    equal(forward["bank"],z[use])
    equal(forward["key"][n:],key)
    equal(forward["calibration"],b.states(lag[x[:len(lag),0]>=24],2 if site=="Granada" else 4,"renewal"))
    for j,start in enumerate((24,36,48)):
        fit=x[:len(lag),0]<=start-2
        test=(forward["hour"]>=start)&(forward["hour"]<(72 if start==48 else start+12))
        m=int((lag[fit]>0).sum())
        item=entry["cutoffs"][j]
        assert item["events"]==m and item["fit"]==sum(fit) and item["train_max"]==start-2
        assert item["forecast"]==int(test.sum()) and item["cutoff"]==start
        np.testing.assert_allclose(forward["weight"][test],m/(m+16),atol=1.e-14)
        np.testing.assert_allclose(forward["prior"][test],m/fit.sum(),atol=1.e-14)
    for j,name in enumerate(a.NAMES):
        h=forward["heads"]
        if name=="cal_shuffle":
            h=h[prev.exchange(forward["field"],forward["hour"])]
        design,offset=a.design(h,forward["bank"],forward["weight"],forward["prior"],name)
        record=entry["fits"][name]
        scaled=((design-record["center"])/record["scale"]).clip(-4,4)
        matrix=np.c_[np.ones(len(scaled)),scaled]
        coef=np.array(record["coef"])
        shift=matrix@coef
        estimate=np.exp(offset[n:])*np.exp(shift[n:]).clip(.25,4)
        estimate/=estimate.sum(axis=1,keepdims=True)
        split=estimate[:,1 if estimate.shape[1]==2 else 2:].sum(1)
        np.testing.assert_allclose(split,packet["pred"][:,j],rtol=0,atol=1.e-12)
        _,idx,count=np.unique(forward["field"][:n],return_inverse=True,return_counts=True)
        y=forward["calibration"]
        if estimate.shape[1]==2:
            y=(y>=2).astype(int)
        fit=np.exp(offset[:n]+shift[:n])
        fit/=fit.sum(1,keepdims=True)
        fit[np.arange(n),y]-=1
        g=(fit.T@(matrix[:n]/count[idx,None])).T*(n/len(count))+64*coef
        assert np.max(abs(g))<.005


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
        refit_check(site,entry,packet)
        geometry=e.previous(f"issued/{site}.npz")
        survival=b.load(a.previous(f"issued/{site}.npz"))
        path=f"assessment/{site}.npz"
        historical=b.load(ref.pinned(b.HOME/path,old[path]))
        for k in ("field","hour"):
            np.testing.assert_array_equal(packet[k],historical[k])
        for k in ("key","birth"):
            np.testing.assert_array_equal(packet[k],survival[k])
        names=historical["names"].tolist()+["renewal"]+geometry["names"].tolist()+survival["names"].tolist()
        names+=packet["names"].tolist()[:-1]
        p=np.c_[historical["p"],historical["nominee"],geometry["pred"],survival["pred"],packet["pred"][:,:-1]]
        ours=packet["pred"][:,-1]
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
    for name in (*a.NAMES[:-1],"phase_anchor","event_survival"):
        assert score["component_checks"][name]==all(t[name]["absolute"]["975"][0]>0 for t in both)
    path=a.HOME/"verification.json"
    with path.open("x") as stream:
        print(json.dumps(dict(study=896,scores=pin,records=records,decisions=True),indent=2),file=stream)
    print("Verified",b.digest(path),flush=True)


if __name__=="__main__":
    verify(*sys.argv[1:])

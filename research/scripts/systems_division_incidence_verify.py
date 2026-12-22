"""907. Alternate filter, active sets, direct recording errors and selection replay."""
import itertools
import json
import sys
import numpy as np
from scipy.special import logsumexp
from scripts import systems_division_incidence as a
from scripts import systems_division_calibration as cal
from scripts.systems_division_calibration_verify import workload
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
    calibration=field("cal_time")
    assert len(calibration)==26336
    assert (len(local),len(previous),len(earlier),len(geom),len(event))==(23871,21737,20503,23221,24532)
    n=len(loss)
    if n==275:
        sample=np.random.default_rng(876).multinomial(n,np.full(n,1/n),16384)/n
        freq=np.ones(len(sample),int)
    else:
        sample,freq=ref.exact_counts(n)
    w=np.vstack((np.full(n,1/n),(1-np.eye(n))/(n-1),sample))
    keys=names+["full","singles","original","public","history395","history876","history884","history890",
                "history896","local","assignment"]
    values=np.empty((len(w),len(keys)))
    for start in range(0,len(w),256):
        take=slice(start,start+256)
        weighted=(loss.T@w[take].T).T
        values[take]=np.column_stack([weighted[:,:237],weighted.min(1),weighted[:,:237].min(1),
            weighted[:,:26].min(1),weighted[:,24:26].min(1),weighted[:,earlier].min(1),
            weighted[:,previous].min(1),weighted[:,geom].min(1),weighted[:,event].min(1),
            weighted[:,calibration].min(1),weighted[:,local].min(1),w[take]@assignment])
    return keys,w,freq,values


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
    leader=info["comparisons"]["history896"]["winner"]
    chosen=np.mean([p[rows,names.index(k)] for k in leader.split("+")],axis=0)
    largest=max(largest,float(prior.decomposition(info,f[rows],h[rows],lag[rows],birth[rows],rate,ours[rows],
                                          chosen,idx,count)))
    workload(info["review"],rows,idx,count,f,h,lag,p,names,ours,chosen,w,freq)
    assert largest<1.e-8
    return dict(mask=mask,points=len(labels)+1,contrasts=len(keys),rank=rank,
                max_recording_error=record,max_numeric_error=largest)


def chain():
    # Power iteration instead of the constrained solve used at issue.
    states=np.linspace(-2,2,9)
    kernel=np.stack([np.exp(-((states-.8*x)**2)/(.45**2*2)) for x in states])
    kernel/=kernel.sum(axis=1,keepdims=True)
    pi=np.full(9,1./9)@np.linalg.matrix_power(kernel,256)
    pi/=pi.sum()
    return pi,kernel,np.exp(states-np.log(pi@np.exp(states)))


def dynamic(counts,risk):
    pi,kernel,lam=chain()
    logs=np.log(pi)[None,:]
    for k in range(counts.shape[1]):
        weight=logs+np.log(lam)*counts[:,k,None]-lam*risk[:,k,None]
        logs=logsumexp(weight[:,:,None]+np.log(kernel),axis=1)
        logs-=logsumexp(logs,axis=1)[:,None]
    return np.exp(logs)


def recover(prob,lam,pi):
    # Jensen's inequality gives a lower starting hazard. Newton increases it.
    c=-np.log1p(-np.minimum(1.-1.e-16,prob))
    for _ in range(24):
        surv=np.exp(-c[:,None]*lam)
        err=surv@pi-(1-prob)
        if abs(err).max()<2.e-15:
            break
        c+=err/(surv@(pi*lam))
    posterior=1.-np.exp(-c[:,None]*lam)
    posterior[prob==1.]=1.
    np.testing.assert_allclose(posterior@pi,prob,atol=1.e-13,rtol=0.)
    return posterior


def enumerate_bounds(x,bias,f,target):
    # Solve every free-coordinate system and check the remaining derivative signs.
    _,idx,size=np.unique(f,return_inverse=True,return_counts=True)
    w=1./size[idx]
    w*=len(w)/w.sum()
    gram=(x.T*w)@x+4.*np.eye(x.shape[1])
    rhs=(x.T*w)@target+4*bias
    for pattern in itertools.product((0.,1.,-1.),repeat=len(rhs)):
        coef=np.array(pattern)
        free=coef<0.
        coef[free]=np.linalg.solve(gram[np.ix_(free,free)],rhs[free]-gram[np.ix_(free,~free)]@coef[~free])
        if coef.min()<-1.e-12 or coef.max()>1.+1.e-12:
            continue
        grad=gram@coef-rhs
        if abs(coef-np.clip(coef-grad,0,1)).max()<1.e-9:
            return coef
    raise AssertionError("No optimum certified")


def refit_check(site,entry,packet,historical):
    x,f,lag,bank,key=b.inputs(site)
    use=x[:,0]>=24
    y=lag[use[:len(lag)]]>0
    n=len(y)
    assert n==entry["fit"] and y.sum()==entry["events"]
    hour=x[use,0]
    field=f[use]
    np.testing.assert_array_equal(packet["key"],key)
    np.testing.assert_array_equal(packet["birth"],x[len(lag):,2])
    np.testing.assert_array_equal(packet["names"],a.NAMES)
    assert hour[:n].max()==46 and hour[n:].min()==48
    forecasts=bank[use]
    anchor=np.empty(len(hour))
    for start,stop in [(24,36),(36,48),(48,72)]:
        obs=lag[x[:len(lag),0]<=start-2]
        events=(obs>0).sum()
        pick=(hour>=start)&(hour<stop)
        direct=(forecasts[pick,3]+forecasts[pick,7])/2
        anchor[pick]=(events*direct+16*events/len(obs))/(events+16)
    names=historical["names"].tolist()
    legacy=historical["p"][:,names.index("rank_legacy")]
    np.testing.assert_allclose(anchor[n:],historical["p"][:,names.index("phase_anchor")],atol=1.e-12,rtol=0)
    # Construct every forecast from its own recording prefix, independent of row ordering.
    t=x[:,0].astype(int)
    mapping={}
    order=np.lexsort((t,f))
    for row in order:
        mapping.setdefault((f[row],t[row]),row)
    images=sorted(k for k in mapping if k[1]>=24)
    np.testing.assert_array_equal(images,packet["clocks"])
    lookup={k:i for i,k in enumerate(images)}
    group=np.array([lookup[k] for k in zip(field,hour)])
    counts=np.zeros((len(images),4))
    exposure=np.zeros_like(counts)
    missing=0
    for i,(unit,end) in enumerate(images):
        baseline=bank[mapping[unit,end],0]
        for j,k in enumerate(range(end-18,end+1,6)):
            row=mapping.get((unit,k))
            if row is None:
                missing+=1
                continue
            count=round(np.exp(float(x[row,9])))
            counts[i,j]=6*float(x[row,10])*count
            exposure[i,j]=3*baseline*count
    assert missing==entry["missing"]
    pi,_,lam=chain()
    likelihood=recover(anchor,lam,pi)
    full=dynamic(counts,exposure)
    error=float(abs(full-packet["posterior"]).max())
    recent=forecasts[:,1]/forecasts[:,0]
    label_order=np.lexsort((legacy,hour[n:],field[n:]))
    for j,key in enumerate(a.NAMES):
        post=full
        if key=="inc_reset":
            post=dynamic(counts[:,-1:],exposure[:,-1:])
        if key=="inc_lag":
            post=dynamic(counts*np.array([1.,1.,1.,0.]),exposure*np.array([1.,1.,1.,0.]))
        delta=np.sum(post[group]*likelihood,axis=1)-anchor
        if key=="inc_recent":
            delta=1-np.exp(np.log1p(-anchor)*recent)-anchor
        adjusted=anchor+delta
        if key!="inc_direct":
            weak=.1/(anchor+.1)
            parts=[np.ones(len(hour))] if key=="inc_level" else [weak,1-weak]
            signs=[delta] if key=="inc_symmetric" else [np.maximum(delta,0),np.minimum(delta,0)]
            columns=np.column_stack([d*p for d in signs for p in parts])
            init=np.array(([.375] if len(parts)==1 else [.5,.25])*len(signs))
            fit=enumerate_bounds(columns[:n],init,field[:n],y-anchor[:n])
            error=max(error,float(abs(fit-entry["coefficients"][key]).max()))
            adjusted=anchor+columns@fit
        pred=adjusted[n:].copy()
        if key!="inc_raw":
            # Use explicit groups instead of the single global lexicographic assignment.
            groups=np.split(label_order,np.flatnonzero(np.diff(group[n:][label_order]))+1)
            for pick in groups:
                pred[pick]=np.sort(pred[pick])
        error=max(error,float(abs(pred-packet["pred"][:,j]).max()))
    assert error<1.e-10,error
    return error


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
        geometry=e.previous(f"issued/{site}.npz")
        survival=b.load(cal.previous(f"issued/{site}.npz"))
        calibration=b.load(a.previous(f"issued/{site}.npz"))
        path=f"assessment/{site}.npz"
        historical=b.load(ref.pinned(b.HOME/path,old[path]))
        gap=refit_check(site,entry,packet,historical)
        for k in ("field","hour"):
            np.testing.assert_array_equal(packet[k],historical[k])
        for k in ("key","birth"):
            np.testing.assert_array_equal(packet[k],survival[k])
        names=historical["names"].tolist()+["renewal"]+geometry["names"].tolist()+survival["names"].tolist()
        names+=calibration["names"].tolist()+packet["names"].tolist()[:-1]
        p=np.c_[historical["p"],historical["nominee"],geometry["pred"],survival["pred"],calibration["pred"],packet["pred"][:,:-1]]
        ours=packet["pred"][:,-1]
        for mask in ("all","resolved"):
            file=f"{site}_{mask}.npz"
            saved=b.load(ref.pinned(folder/file,score["files"][file]))
            check=replay(mask,historical["field"],historical["hour"],historical["lag"],names,p,ours,
                         saved,score["panels"][site][mask],packet["birth"],2 if site=="Granada" else 4)
            check["site"]=site
            check["filter_and_fit_gap"]=gap
            records.append(check)
            print(check,flush=True)
        del historical,p,saved
    both=[score["panels"][s]["all"]["comparisons"] for s in ("Clemson20","Granada")]
    assert score["passed"]==all(t["full"]["absolute"]["99375"][0]>0 and t["full"]["omission"][0]>0
                               and t["assignment"]["absolute"]["975"][0]>0 for t in both)
    for name in (*a.NAMES[:-1],"phase_anchor","rank_legacy","event_survival","cal_time"):
        assert score["component_checks"][name]==all(t[name]["absolute"]["975"][0]>0 for t in both)
    assert score["incidence"]==all(score["component_checks"][k] for k in
                                    ("rank_legacy","inc_reset","inc_lag","inc_recent"))
    path=a.HOME/"verification.json"
    with path.open("x") as stream:
        print(json.dumps(dict(study=907,scores=pin,records=records,decisions=True),indent=2),file=stream)
    print("Verified",b.digest(path),flush=True)


if __name__=="__main__":
    verify(*sys.argv[1:])

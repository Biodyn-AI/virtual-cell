"""896. Brier comparisons plus alert workload and benefit at a fixed threshold."""
import itertools
import json
import sys
import numpy as np
from scripts import systems_division_calibration as a
from scripts import systems_division_events_score as prior
from scripts import systems_division_events_order as order
from scripts import systems_division_trajectories as prev
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as old

OUT=a.HOME/"assessment"


def source(site,issued):
    current=b.load(b.checked(a.HOME/f"issued/{site}.npz",issued["sites"][site]["file"]))
    proof=b.load(a.previous(f"issued/{site}.npz"))
    earlier=json.loads(a.previous("issued/issued.json").read_text())
    f,h,lag,names,p,nominee,birth=prior.source(site,earlier)
    for k in ("key","field","hour","birth"):
        np.testing.assert_array_equal(current[k],proof[k])
    np.testing.assert_array_equal(current["names"],a.NAMES)
    names.extend(["event_survival",*a.NAMES[:-1]])
    return f,h,lag,names,np.c_[p,nominee,current["pred"][:,:-1]],current["pred"][:,-1],birth


def roster(names):
    b.require(len(names)==len(set(names))==229 and names[221]=="event_survival","Method roster")
    labels=names+[u+"+"+v for u,v in itertools.combinations(names,2)]
    shared=old.OTHER|set(names[167:178])
    local=[i for i,k in enumerate(labels) if not shared.intersection(k.split("+"))]
    def previous(n):
        bank=set(names[:n])
        return [i for i,k in enumerate(labels) if set(k.split("+"))<=bank]
    g=dict(full=slice(None),singles=slice(0,len(names)),original=slice(0,26),public=slice(24,26),
           history395=previous(202),history876=previous(208)+[208],history884=previous(215)+[215],
           history890=previous(221)+[221],local=local)
    b.require([len(labels),len(g["history395"]),len(g["history876"]),len(g["history884"]),
               len(g["history890"]),len(local)]==[26335,20503,21737,23221,24532,22155],"Field size")
    return labels,g


def compare(names,loss,own,chance):
    labels,groups=roster(names)
    weights,mass=old.draws(len(own))
    def reduce(table):
        selected=[table[:,idx].min(1) for idx in groups.values()]
        return np.column_stack([table[:,:len(names)],*selected])
    point=loss.mean(0)
    omitted=reduce((loss.sum(0)-loss)/(len(own)-1))
    omitted=np.column_stack([omitted,(chance.sum()-chance)/(len(own)-1)])
    omitted-=((own.sum()-own)/(len(own)-1))[:,None]
    sampled=np.empty((len(weights),len(names)+len(groups)))
    for start in range(0,len(weights),192):
        take=slice(start,start+192)
        sampled[take]=reduce(weights[take]@loss)
    sampled=np.column_stack([sampled,weights@chance])
    errors=weights@own
    comparisons={}
    for col,name in enumerate([*names,*groups,"assignment"]):
        if name=="assignment":
            winner,score=name,chance.mean()
        elif name in groups:
            possible=np.arange(len(point))[groups[name]]
            best=possible[point[possible].argmin()]
            winner,score=labels[best],point[best]
        else:
            winner,score=name,point[col]
        rival=sampled[:,col]
        zero=int(mass[rival<=0].sum())
        delta=rival-errors
        gap=score-own.mean()
        comparisons[name]=dict(winner=winner,brier=score,gain=gap,pct=100*gap/score if score>0 else None,
            absolute=old.limits(delta,mass),relative=old.limits(100*delta/rival,mass) if not zero else None,
            undefined=zero,omission=[omitted[:,col].min(),omitted[:,col].max()])
    return labels,dict(comparisons=comparisons,nominee=own.mean(),draws=int(mass.sum()),rivals=len(labels),
        rank=1+int(np.count_nonzero(point<own.mean())),ties=int(np.count_nonzero(point==own.mean())))


def alerts(y,p,f):
    flag=p>=.1
    found=int(np.sum(y&flag))
    total=int(flag.sum())
    _,idx,n=np.unique(f,return_inverse=True,return_counts=True)
    benefit=1000*np.bincount(idx,weights=flag*np.where(y,1.,-1/9))/n
    summary=dict(alerts=total,found=found,missed=int(y.sum())-found,false=total-found,
                 precision=found/total if total else None,benefit=float(benefit.mean()))
    return summary,benefit


def utility(f,h,lag,names,p,ours,leader):
    y=lag>0
    current,own=alerts(y,ours,f)
    units=np.unique(f)
    draws,mass=old.draws(len(units))
    omission=(1-np.eye(len(units)))/(len(units)-1)
    def contrast(summary,boot,dropped):
        gaps=omission@own-dropped
        summary.update(gain=current["benefit"]-summary["benefit"],
                       intervals=old.limits(draws@own-boot,mass),omission=[gaps.min(),gaps.max()])
        return summary
    controls={}
    for name,q in [("none",np.zeros(len(f))),("all",np.ones(len(f))),
                   ("phase_anchor",p[:,names.index("phase_anchor")]),
                   ("event_survival",p[:,names.index("event_survival")]),("historical",leader)]:
        summary,values=alerts(y,q,f)
        controls[name]=contrast(summary,draws@values,omission@values)
    bank=np.empty((len(units),len(names)))
    for i,unit in enumerate(units):
        rows=f==unit
        benefit=np.where(y[rows],1.,-1/9)
        bank[i]=1000*(benefit@(p[rows]>=.1))/len(benefit)
    best=int(bank.mean(0).argmax())
    summary,values=alerts(y,p[:,best],f)
    np.testing.assert_allclose(values,bank[:,best],rtol=0,atol=1.e-9)
    summary.update(winner=names[best])
    controls["singles"]=contrast(summary,(draws@bank).max(1),(omission@bank).max(1))
    return dict(ours=current,controls=controls,
                partition=order.partition(f,h,y.astype(float),ours,leader))


def evaluate(site,issued):
    f,h,lag,names,p,nominee,birth=source(site,issued)
    summaries={}
    for mask,use in [("all",np.ones(len(f),bool)),("resolved",lag>=0)]:
        units,idx,count=np.unique(f[use],return_inverse=True,return_counts=True)
        y=lag[use]>0
        filtered=p if mask=="all" else p[use]
        loss,own,chance=old.losses(f[use],h[use],y,filtered,[nominee[use]])
        labels,info=compare(names,loss,own,chance)
        b.require(np.min(abs(loss.mean(0)-own.mean()))>1.e-14,"Possible duplicated forecast")
        previous=b.load(a.previous(f"assessment/{site}_{mask}.npz"))
        np.testing.assert_array_equal(previous["units"],units)
        lookup={name:i for i,name in enumerate(labels)}
        mapped=[lookup[k] for k in previous["labels"]]
        gap=max(abs(loss[:,mapped]-previous["loss"]).max(),abs(loss[:,221]-previous["candidate"]).max())
        b.require(len(mapped)==24531 and gap<2.e-12,"890 loss mismatch")
        info.update(n=len(y),events=int(y.sum()),interruptions=int((lag[use]<0).sum()),units=len(units),
                    historical_max_error=gap)
        components={}
        for name in ("full","history890","phase_anchor","event_survival",*a.NAMES[:-1]):
            winner=info["comparisons"][name]["winner"]
            rival=np.mean([filtered[:,names.index(k)] for k in winner.split("+")],axis=0)
            improvement=((rival-y)**2-(nominee[use]-y)**2)/(len(units)*count[idx])
            components[name]=dict(event=improvement[y].sum(),negative=improvement[lag[use]==0].sum(),
                                  interrupted=improvement[lag[use]<0].sum())
            if name=="history890":
                info["breakdown"]=prior.diagnose(f[use],h[use],lag[use],birth[use],2 if site=="Granada" else 4,
                                                 nominee[use],rival)
                info["review"]=utility(f[use],h[use],lag[use],names,filtered,nominee[use],rival)
        info["components"]=components
        summaries[mask]=info
        np.savez(OUT/f"{site}_{mask}.npz",labels=labels,loss=loss,candidate=own,chance=chance,units=units)
        print(site,mask,"rank",info["rank"],info["comparisons"]["full"],flush=True)
        del filtered,previous
    return summaries


def run(pin,release):
    a.freeze(pin)
    issued=json.loads(b.checked(a.HOME/"issued/issued.json",release).read_text())
    b.require(issued["lock"]==pin and list(issued["sites"])==list(b.SITES),"Incomplete issuance")
    for site,entry in issued["sites"].items():
        b.checked(a.HOME/f"issued/{site}.npz",entry["file"])
    OUT.mkdir()
    panels={site:evaluate(site,issued) for site in b.SITES}
    primary=[panels[site]["all"]["comparisons"] for site in list(b.SITES)[:2]]
    passed=all(min(t["full"]["absolute"]["99375"][0],t["full"]["omission"][0],
                   t["assignment"]["absolute"]["975"][0])>0 for t in primary)
    checks={k:all(t[k]["absolute"]["975"][0]>0 for t in primary) for k in (*a.NAMES[:-1],"phase_anchor","event_survival")}
    files={p.name:b.digest(p) for p in sorted(OUT.glob("*.npz"))}
    scores=OUT/"scores.json"
    with scores.open("x") as stream:
        print(json.dumps(dict(study=896,issued=release,lock=pin,files=files,panels=panels,
                              passed=passed,component_checks=checks),allow_nan=False),file=stream)
    print("Scores",b.digest(scores),flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])

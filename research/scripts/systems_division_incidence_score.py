"""907. Full field through 896 and comparisons to simpler incidence updates."""
import itertools
import json
import sys
import numpy as np
from scripts import systems_division_incidence as a
from scripts import systems_division_calibration_score as calibration
from scripts import systems_division_events_score as prior
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as old

OUT=a.HOME/"assessment"


def source(site,issued):
    current=b.load(b.checked(a.HOME/f"issued/{site}.npz",issued["sites"][site]["file"]))

    earlier=json.loads(a.previous("issued/issued.json").read_text())
    f,h,lag,names,p,nominee,birth=calibration.source(site,earlier)
    for k,j in [("field",f),("hour",h),("birth",birth),("names",a.NAMES)]:
        np.testing.assert_array_equal(current[k],j)
    with np.load(a.previous(f"issued/{site}.npz")) as proof:
        np.testing.assert_array_equal(current["key"],proof["key"])
    names.extend(["cal_time",*a.NAMES[:-1]])
    return f,h,lag,names,np.c_[p,nominee,current["pred"][:,:-1]],current["pred"][:,-1],birth


def roster(names):
    b.require(len(names)==len(set(names))==237 and names[229]=="cal_time","Method roster")
    labels=names+[u+"+"+v for u,v in itertools.combinations(names,2)]
    shared=old.OTHER|set(names[167:178])
    local=[i for i,k in enumerate(labels) if not shared.intersection(k.split("+"))]
    def previous(n):
        bank=set(names[:n])
        return [i for i,k in enumerate(labels) if set(k.split("+"))<=bank]
    g=dict(full=slice(None),singles=slice(0,len(names)),original=slice(0,26),public=slice(24,26),
           history395=previous(202),history876=previous(208)+[208],history884=previous(215)+[215],
           history890=previous(221)+[221],history896=previous(229)+[229],local=local)
    b.require([len(labels),len(g["history395"]),len(g["history876"]),len(g["history884"]),
               len(g["history890"]),len(g["history896"]),len(local)]==
               [28203,20503,21737,23221,24532,26336,23871],"Field size")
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


utility=calibration.utility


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
        gap=max(abs(loss[:,mapped]-previous["loss"]).max(),abs(loss[:,229]-previous["candidate"]).max())
        b.require(len(mapped)==26335 and gap<2.e-12,"896 loss mismatch")
        info.update(n=len(y),events=int(y.sum()),interruptions=int((lag[use]<0).sum()),units=len(units),
                    historical_max_error=gap)
        components={}
        for name in ("full","history896","phase_anchor","rank_legacy","event_survival","cal_time",*a.NAMES[:-1]):
            winner=info["comparisons"][name]["winner"]
            rival=np.mean([filtered[:,names.index(k)] for k in winner.split("+")],axis=0)
            improvement=((rival-y)**2-(nominee[use]-y)**2)/(len(units)*count[idx])
            components[name]=dict(event=improvement[y].sum(),negative=improvement[lag[use]==0].sum(),
                                  interrupted=improvement[lag[use]<0].sum())
            if name=="history896":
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
    checks={k:all(t[k]["absolute"]["975"][0]>0 for t in primary) for k in (*a.NAMES[:-1],"phase_anchor","rank_legacy","event_survival","cal_time")}
    contribution=all(checks[k] for k in ("inc_reset","inc_lag","inc_recent","rank_legacy"))
    files={p.name:b.digest(p) for p in sorted(OUT.glob("*.npz"))}
    scores=OUT/"scores.json"
    with scores.open("x") as stream:
        print(json.dumps(dict(study=907,issued=release,lock=pin,files=files,panels=panels,
                              passed=passed,incidence=contribution,component_checks=checks),allow_nan=False),file=stream)
    print("Scores",b.digest(scores),flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])

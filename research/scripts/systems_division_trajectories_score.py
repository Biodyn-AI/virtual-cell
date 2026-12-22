"""884. Score the full historical bank and the frozen annotation-geometry arms."""
import itertools
import json
import sys
import numpy as np
from scripts import systems_division_trajectories as a
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as old

OUT=a.HOME/"assessment"


def prior(name):
    sha=b.manifest(b.HOME/"SHA256SUMS",a.PRIOR)[name]
    return b.load(b.checked(b.HOME/name,sha))


def source(site,issued):
    current=b.load(b.checked(a.HOME/f"issued/{site}.npz",issued["sites"][site]["file"]))
    proof=prior(f"issued/{site}.npz")
    earlier=prior(f"assessment/{site}.npz")
    equal=np.testing.assert_array_equal
    equal(current["names"],a.NAMES)
    equal(proof["names"],b.NAMES)
    for k in ("key","field","hour"):
        equal(current[k],proof[k])
        if k!="key":
            equal(current[k],earlier[k])
    equal(earlier["p"][:,-6:],proof["pred"][:,:-1])
    equal(earlier["nominee"],proof["pred"][:,-1])
    names=earlier["names"].tolist()
    equal(current["refs"],earlier["p"][:,[names.index(k) for k in a.SOURCES]])
    names+=["renewal",*a.NAMES[:-1]]
    p=np.column_stack([earlier["p"],earlier["nominee"],current["pred"][:,:-1]])
    return current["field"],current["hour"],earlier["lag"],names,p,current["pred"][:,-1]


def roster(names):
    b.require(len(names)==len(set(names))==215 and names[208]=="renewal","Method roster")
    labels=names+[u+"+"+v for u,v in itertools.combinations(names,2)]
    shared=old.OTHER|set(names[167:178])
    local=[i for i,k in enumerate(labels) if not shared.intersection(k.split("+"))]
    def previous(n):
        bank=set(names[:n])
        return [i for i,k in enumerate(labels) if set(k.split("+"))<=bank]
    g=dict(full=slice(None),singles=slice(0,len(names)),original=slice(0,26),public=slice(24,26),
           history395=previous(202),history876=previous(208)+[208],local=local)
    b.require([len(labels),len(g["history395"]),len(g["history876"]),len(local)]
              ==[23220,20503,21737,19306],"Field size")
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


def evaluate(site,issued):
    f,h,lag,names,p,nominee=source(site,issued)
    summaries={}
    for mask,use in [("all",np.ones(len(f),bool)),("resolved",lag>=0)]:
        units,idx,count=np.unique(f[use],return_inverse=True,return_counts=True)
        y=lag[use]>0
        loss,own,chance=old.losses(f[use],h[use],y,p if mask=="all" else p[use],[nominee[use]])
        labels,info=compare(names,loss,own,chance)
        previous=prior(f"assessment/{site}_{mask}.npz")
        np.testing.assert_array_equal(previous["units"],units)
        lookup={name:i for i,name in enumerate(labels)}
        mapped=[lookup[k] for k in previous["labels"]]
        gap=max(abs(loss[:,mapped]-previous["loss"]).max(),abs(loss[:,208]-previous["candidate"]).max())
        b.require(len(mapped)==21736 and gap<2.e-12,"876 loss mismatch")
        info.update(n=len(y),events=int(y.sum()),interruptions=int((lag[use]<0).sum()),units=len(units),
                    historical_max_error=gap)
        components={}
        for name in ("full","history876","pose_consensus","pose_plain","pose_static"):
            winner=info["comparisons"][name]["winner"]
            rival=np.mean([p[use,names.index(k)] for k in winner.split("+")],axis=0)
            improvement=((rival-y)**2-(nominee[use]-y)**2)/(len(units)*count[idx])
            components[name]=dict(event=improvement[y].sum(),negative=improvement[lag[use]==0].sum(),
                                  interrupted=improvement[lag[use]<0].sum())
        info["components"]=components
        summaries[mask]=info
        np.savez(OUT/f"{site}_{mask}.npz",labels=labels,loss=loss,candidate=own,chance=chance,units=units)
        print(site,mask,"rank",info["rank"],info["comparisons"]["full"],flush=True)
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
    checks={k:all(t[k]["absolute"]["975"][0]>0 for t in primary) for k in a.NAMES[:-1]}
    files={p.name:b.digest(p) for p in sorted(OUT.glob("*.npz"))}
    scores=OUT/"scores.json"
    with scores.open("x") as stream:
        print(json.dumps(dict(study=884,issued=release,lock=pin,files=files,panels=panels,
                              passed=passed,component_checks=checks),allow_nan=False),file=stream)
    print("Scores",b.digest(scores),flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])

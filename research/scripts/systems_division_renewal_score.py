"""Study 876, paired recording comparisons after all three forecasts are sealed."""
import itertools
import json
from math import factorial
import sys
import numpy as np
from scripts import systems_division_renewal as m

ROOT = m.HOME/"assessment"
OTHER = {"pooled_shared","pooled_flat","pooled_recent","blend_flat","blend_recent",
         "pooled_boost","blend_boost","shared_motion"}
LEVELS = {"95":.025,"975":.0125,"99375":.003125}


def source(site,issued):
    """Recover the 202 method vectors directly from the archived acquisition pins."""
    tag = "history_"+site
    review = json.loads(m.previous("scored.json").read_text())["checks"][tag]
    current = m.load(m.checked(m.HOME/"issued"/(site+".npz"),issued["sites"][site]["file"]))
    equal = np.testing.assert_array_equal
    equal(current["names"],m.NAMES)
    field,hour,key = (current[k] for k in ("field","hour","key"))
    verified = [(m.BASE/path,pin) for path,pin in review["sources"].items()
                if path.endswith(".npz") and not path.endswith("_losses.npz")]
    verified.extend([(m.BASE/"2026-12-17-division-truncation"/(tag+".npz"),review["prior371"]),
                     (m.BASE/"2026-12-17-live-observation"/(tag+".npz"),review["prior390"]),
                     (m.previous(tag+".npz"),m.digest(m.previous(tag+".npz")))])
    bank = np.empty((len(field),208),order="F")
    names = []
    lag = None
    def add(label,prob):
        m.require(label not in names and "+" not in label,"Duplicate method")
        bank[:,len(names)] = prob
        names.append(label)
    for path,pin in verified:
        with np.load(m.checked(path,pin),allow_pickle=False) as packet:
            equal(packet["field"],field)
            equal(packet["key"],key)
            if "hour" in packet:
                equal(packet["hour"],hour)
            if path.name=="query.npz":
                equal(packet["x"][:,0],hour)
            elif path.name=="later.npz":
                lag = packet["lag"]
            elif "image-rate" in str(path):
                for name in packet.files:
                    if name not in ("field","key"):
                        add(name,packet[name])
            elif "lost-track" in str(path):
                for name in ("tree_three","six_timing","calibrated_six"):
                    add(name,packet[name])
            elif "sisters" in str(path):
                for method,col in (("sister","sister"),("sister_own","own"),("sister_separate","separate")):
                    add(method,packet[col])
            else:
                for name,prob in zip(packet["names"].tolist(),packet["prob"].T,strict=True):
                    if "division-phase" in str(path) and name=="phase_no_lineage":
                        name="countdown_no_lineage"
                    add(name,prob)
    m.require(len(names)==202 and names[-1]=="vector_turn" and names[166]=="conditional_order"
              and names[25]=="tabdpt" and names[177]=="truncated_age","Method roster")
    m.states(lag,2 if site=="Granada" else 4,"renewal")
    for name,p in zip(m.NAMES[:-1],current["pred"].T[:-1],strict=True):
        add(name,p)
    m.require(np.isfinite(bank).all() and bank.min()>=0 and bank.max()<=1,"Probability range")
    return field,hour,lag,names,bank,current["pred"][:,-1]


def losses(f,h,y,p,nominee):
    units = np.unique(f)
    i,j = np.triu_indices(p.shape[1],1)
    error = np.empty((len(units),p.shape[1]+len(i)))
    candidate,assignment = np.empty(len(units)),np.empty(len(units))
    forecast = nominee[0]
    for k,g in enumerate(units):
        take = np.flatnonzero(f==g)
        truth,prob = y[take],forecast[take]
        residual = p[take]-truth[:,None]
        gram = (residual.T@residual)/len(take)
        singles = np.diag(gram)
        error[k,:len(singles)] = singles
        error[k,len(singles):] = (singles[i]+singles[j]+2*gram[i,j])*.25
        candidate[k] = np.mean((truth-prob)**2)
        _,idx = np.unique(h[take],return_inverse=True)
        rate = np.bincount(idx,weights=truth)/np.bincount(idx)
        assignment[k] = np.mean(prob**2+rate[idx]*(1-2*prob))
    return error,candidate,assignment


def draws(n):
    if n<=7:
        rows = np.array([np.bincount(r,minlength=n)
                         for r in itertools.combinations_with_replacement(range(n),n)])
        facts = np.array([factorial(i) for i in range(n+1)])
        mass = factorial(n)//np.prod(facts[rows],axis=1)
        m.require(mass.sum()==n**n,"Enumerated draw count")
        return rows/n,mass
    m.require(n==275,"Wrong recording count")
    return np.random.default_rng(876).multinomial(n,[1/n]*n,16384)/n,np.ones(16384,dtype=int)


def limits(values,mass):
    order = np.argsort(values)
    last = np.cumsum(mass[order])
    def at(q):
        pos = (last[-1]-1)*q
        lower = np.floor(pos)
        a,b = values[order[np.searchsorted(last,[lower,np.ceil(pos)],side="right")]]
        return float(a+(b-a)*(pos-lower))
    return {tag:[at(q),at(1-q)] for tag,q in LEVELS.items()}


def labels_and_groups(names):
    pairs = list(itertools.combinations(range(len(names)),2))
    labels = names+[names[i]+"+"+names[j] for i,j in pairs]
    allowed = set(names)-OTHER-set(names[167:178])
    group = dict(full=slice(None),singles=slice(0,len(names)),original=slice(0,26),public=slice(24,26),
                 prior=[j for j,k in enumerate(labels) if set(k.split("+"))<=set(names[:202])],
                 local=[j for j,k in enumerate(labels) if set(k.split("+"))<=allowed])
    m.require(len(labels)==21736 and len(group["prior"])==20503 and len(group["local"])==17955,
              "Incomplete comparison field")
    return labels,group


def summarize(names,error,candidate,chance):
    labels,groups = labels_and_groups(names)
    weights,mass = draws(len(error))
    def reduce(table):
        selected = [table[:,cols].min(axis=1) for cols in groups.values()]
        return np.column_stack([table[:,:len(names)],*selected])
    point = error.mean(0)
    deleted = (error.sum(0)-error)/(len(error)-1)
    drops = (candidate.sum()-candidate)/(len(error)-1)
    counts = len(names)+len(groups)
    sampled = np.empty((len(weights),counts))
    for start in range(0,len(weights),192):
        take = slice(start,start+192)
        sampled[take] = reduce(weights[take]@error)
    simulated = weights@candidate
    sampled = np.column_stack((sampled,weights@chance))
    omitted = np.column_stack((reduce(deleted),(chance.sum()-chance)/(len(error)-1)))-drops[:,None]
    comparisons = {}
    for j,key in enumerate([*names,*groups,"assignment"]):
        if j<len(names):
            winner,rival = key,point[j]
        elif j<counts:
            available = np.arange(len(point))[groups[key]]
            best = available[point[available].argmin()]
            winner,rival = labels[best],point[best]
        else:
            winner,rival = key,chance.mean()
        competitors = sampled[:,j]
        delta = competitors-simulated
        zero = int(mass[competitors<=0].sum())
        change = rival-candidate.mean()
        comparisons[key] = dict(winner=winner,brier=rival,gain=change,
            pct=100*change/rival if rival>0 else None,
            absolute=limits(delta,mass),relative=limits(100*delta/competitors,mass) if not zero else None,
            undefined=zero,omission=[omitted[:,j].min(),omitted[:,j].max()])
    return labels,dict(comparisons=comparisons,nominee=candidate.mean(),
        rank=1+int(np.sum(point<candidate.mean())),ties=int(np.sum(point==candidate.mean())),
        draws=int(mass.sum()),rivals=len(labels))


def legacy(site,mask,labels,error,units):
    old = m.load(m.previous(f"history_{site}_{mask}_loss.npz"))
    np.testing.assert_array_equal(old["units"],units)
    columns = {k:i for i,k in enumerate(labels)}
    before = [columns[k] for k in old["names"]]
    m.require(len(before)==20301, "Study 395 field size")
    gap = max(abs(error[:,before]-old["loss"]).max(),
              abs(error[:,columns["vector_turn"]]-old["candidate"]).max())
    m.require(gap<2e-12, "Study 395 mismatch")
    return float(gap)


def evaluate(site,issued):
    f,h,lag,names,p,nominee = source(site,issued)
    np.savez(ROOT/(site+".npz"),field=f,hour=h,lag=lag,names=names,p=p,nominee=nominee)
    summaries = {}
    for mask,use in [("all",np.ones(len(f),bool)),("resolved",lag>=0)]:
        units,idx,size = np.unique(f[use],return_inverse=True,return_counts=True)
        y = lag[use]>0
        filtered = p if mask=="all" else p[use]
        loss,our,chance = losses(f[use],h[use],y,filtered,[nominee[use]])
        del filtered
        labels,info = summarize(names,loss,our,chance)
        gap = legacy(site,mask,labels,loss,units)
        info.update(n=len(y),events=int(y.sum()),interruptions=int((lag[use]<0).sum()),
                    units=len(units),historical_max_error=gap)
        components = {}
        for reference in ("full","renewal_anchor"):
            title = info["comparisons"][reference]["winner"]
            rival = np.mean([p[use,names.index(k)] for k in title.split("+")],axis=0)
            gain = ((rival-y)**2-(nominee[use]-y)**2)/(len(units)*size[idx])
            components[reference] = dict(event=gain[y].sum(),negative=gain[lag[use]==0].sum(),
                                         interrupted=gain[lag[use]<0].sum())
        info["components"] = components
        summaries[mask] = info
        np.savez(ROOT/f"{site}_{mask}.npz",labels=labels,loss=loss,candidate=our,chance=chance,units=units)
        print(site,mask,"rank",info["rank"],"of",len(labels)+1,info["comparisons"]["full"],flush=True)
    return summaries


def run(pin,release):
    m.freeze(pin)
    issued = json.loads(m.checked(m.HOME/"issued/issued.json",release).read_text())
    m.require(issued["lock"]==pin and list(issued["sites"])==list(m.SITES),"Incomplete issuance")
    for site,entry in issued["sites"].items():
        m.checked(m.HOME/f"issued/{site}.npz",entry["file"])
    ROOT.mkdir()
    panels = {site:evaluate(site,issued) for site in m.SITES}
    primary = [panels[name]["all"]["comparisons"] for name in list(m.SITES)[:2]]
    passed = all(d["full"]["absolute"]["99375"][0]>0 and d["full"]["omission"][0]>0 for d in primary)
    attribution = {key:all(d[key]["absolute"]["975"][0]>0 for d in primary)
                   for key in m.NAMES[1:-1]}
    files = {path.name:m.digest(path) for path in sorted(ROOT.glob("*.npz"))}
    scores = ROOT/"scores.json"
    with scores.open("x") as stream:
        print(json.dumps(dict(study=876,issued=release,lock=pin,files=files,panels=panels,
                              passed=passed,component_checks=attribution),allow_nan=False),file=stream)
    print("Scores",m.digest(scores),flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])

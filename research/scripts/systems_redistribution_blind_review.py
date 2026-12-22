"""Study 820. Control-only audit with independent numerical helpers adapted from 815."""
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np


REPO = Path(__file__).resolve().parents[1]
BASE = Path("/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses")
PREFIX = "2026-12-18-systems-redistribution-blind-"
HERE = BASE/(PREFIX+"review")
PLAN = "dc65bb3de46abeec14aa8faadb1331672d021f15e256b2aa2ca677a08232feb6"
HISTORY = "results/systems_oxygen_test_lock.json"
HISTORY_PIN = "1c68d40bbe9ad4a5d7dc20e6f5e4b584983d2e607b46d2ee9f8a1f060f32eef3"
CODE = ("docs/repeat_systems_redistribution_blind_review_plan.md",
        "scripts/systems_redistribution_blind_review.py","tests/test_systems_redistribution_blind_review.py",HISTORY)
SOURCES = {"drug":(811,"1915feedcdc4b8d7514ab1a8180ab1c53260875d7c835cbf11e7ae6c45ef4000",
                   "8055723d438696302079358548ca735a58667f5e5e04af29c6cce544a25981df"),
           "state":(814,"0e0b77e9e5282d921a9bb33250108f67fa1b3c461db56e1d192c70890686b0f8",
                    "1855c1ad8bf0b3241add8764950924d3bb6629c2ce0607ed5d8e768964569416")}
LOCKS = {"inputs":"023a579f4d9038bc6187785347528b15baef543f4149d6c32916713c23c60fca",
         "controls":"2579fed14e5a250ebe53fee8ff561ec2a1ec496c9c5c5b54830f1fab32e80a33",
         "model":"031b1fe9efef65402a53f6a63137b438c8c7125352d0cbc76905f892d83bd0a4"}
ASSESSMENT = "7289e86e3a69b23ee57d947433359d06b885ac2661f0b98f3cff0b15738d9bd3"
SCORE_PLAN = "2d4a30129dff12e529b045f6cee4ab4a15403cf17eb7d3d1fe2f9fa64cecaf74"
ATLAS = "28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264"
SITES = {"drug":{"NYU":2,"MontrealC":3,"MontrealD":3},"state":{"Brown":3,"Leuven":3}}
INDEPENDENT = {"drug":("NYU","MontrealC"),"state":("Brown","Leuven")}
PRIMARY = "transport_median"
SECONDARY = "transport_shrunk"
CANDIDATES = (PRIMARY,SECONDARY)
LEAD = ("unrestricted","field")
LEVELS = ("95","97_5","98_75","99_375")
SEED = 689
ALPHA = .05/(819*820*8)


def gate():
    if sys.platform=='darwin':
        while subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']).strip()!=b'1':
            time.sleep(8)


def auth(path,pin):
    assert path.is_file() and path.resolve()==path
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==pin, path.name
    return path


def read(path,pin):
    return json.loads(auth(path,pin).read_bytes())

def split(chrom):
    names,codes,freq=np.unique(chrom,return_inverse=True,return_counts=True)
    order=np.lexsort((names,-freq))
    assignment=np.empty(len(names),dtype=int)
    mass=[0]*4
    for i in order:
        group=min(range(4),key=mass.__getitem__)
        mass[group]+=int(freq[i])
        assignment[i]=group
    return assignment[codes]

def bound(difference,counts,alpha):
    """Compute each Chernoff shift after subtracting the minimum, then bound ratios."""
    n,m=difference.shape
    support=np.inf
    exponential=np.inf
    for offset in range(0,m,1024):
        col=difference[:,offset:offset+1024]
        floor=col.min(0)
        sigma=np.maximum(1.e-10,col.std(0))
        support=min(support,(col/counts[:,None]).min())
        valid=np.full(len(floor),-np.inf)
        for power in range(-3,5):
            inv=sigma/(2.**power)
            mean=np.exp((floor-col)/inv).mean(0)
            limit=floor+inv*(np.log(alpha/m)/n-np.log(mean))
            valid=np.maximum(valid,np.minimum(limit/counts.max(),limit/counts.min()))
        exponential=min(exponential,valid.min())
    return dict(alpha=alpha,rivals=m,support=float(support),exponential=float(exponential),
                lower=float(max(support,exponential)))


def differences(mine,rival,draws):
    assert rival.min()>=0
    gain = rival-mine
    rel = np.full_like(gain,np.nan)
    rel[rival>0] = 100.*gain[rival>0]/rival[rival>0]
    row = dict(loss=float(mine[0]),rival_loss=float(rival[0]),gain=float(gain[0]),
               gain_pct=float(rel[0]) if rival[0]>0 else None,draws=draws,
               omissions=gain[1:-draws].tolist(),undefined=int(np.sum(rival[-draws:]==0)))
    for suffix,column in [('',gain),('_pct',rel)]:
        ordered = np.sort(column[-draws:])
        for label,alpha in [('95',.025),('97_5',.0125),('98_75',.00625),('99_375',.003125)]:
            for tag,p in [('lower',alpha),('upper',1.-alpha)]:
                t = (draws-1)*p
                lo = int(t)
                row[tag+suffix+'_'+label] = (float(ordered[lo]+(ordered[lo+1]-ordered[lo])*(t-lo))
                    if np.isfinite(ordered[-1]) else None)
    return row


TRANSFER = "serum_Trento serum_Karolinska oxygen_Barcelona oxygen_Karolinska drug_Colorado drug_Karolinska all_mean all_median domain_mean domain_median".split()
REGRESSORS = "pooled_ridge pooled_boost domain_ridge domain_boost".split()
METHODS = read(REPO/HISTORY,HISTORY_PIN)["methods"][:115]
METHODS += [f"{k}.{s}" for k in ("observed","profile_average","four_adjustment") for s in TRANSFER]
METHODS += REGRESSORS+["transport_"+tag for tag in
        "median matched all no_atlas no_sequence assay flat gap shrunk joint".split()]


def panels(pair):
    return {name+"_"+tag:(name,q) for tag,q in (("primary",.1),("sensitivity",1.)) for name in SITES[pair]}


def endpoints(r):
    subsets = {"all":tuple(range(r))}
    for j in range(r):
        subsets["omit"+str(j+1)] = (j,)
        subsets["drop"+str(j+1)] = tuple(i for i in range(r) if i!=j)
    return subsets


def close(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b),set(a)^set(b)
        return max((close(a[k],b[k]) for k in a),default=0.)
    if a is None or isinstance(a,(int,bool,str)):
        assert a==b
        return 0.
    x,y = np.asarray(a),np.asarray(b)
    assert x.shape==y.shape
    if x.dtype.kind in "Ubiu":
        assert np.array_equal(x,y)
        return 0.
    gap = float(np.max(np.abs(x-y)))
    assert gap<1.e-9,gap
    return gap


def targets(raw,groups,q):
    r = raw.shape[-1]
    assert r in (2,3) and q in (.1,1.) and set(groups)==set(range(4)) and raw.shape==(len(groups),2,2,r)
    assert np.isfinite(raw).all() and raw.min()>=0.
    ref = np.empty((len(raw),r))
    truth = np.empty_like(ref)
    for k in range(4):
        held = groups==k
        changes = np.zeros((held.sum(),2,r))
        for t,f,j in np.ndindex(2,2,r):
            column = raw[:,t,f,j]
            train = column[(groups!=k) & (column>0)]
            assert len(train)
            log = np.log2(1.+column[held]/(q*np.median(train)))
            changes[:,f,j] += (2*t-1)*log
        ref[held] = changes[:,1]-changes[:,0]
        for j in range(r):
            others = [i for i in range(r) if j!=i]
            mean = sum(changes[:,:,i] for i in others)/(r-1)
            truth[held,j] = mean[:,1]-mean[:,0]
    return truth,ref


def field(names):
    assert len(set(names))==len(names)
    labels = list(names)
    terms = [(i,i,1.) for i in range(len(names))]
    for a,b in combinations(range(len(names)),2):
        for weight in (25,50,75):
            labels.append(f"{weight}%:{names[a]}+{names[b]}")
            terms.append((a,b,weight/100))
    assert len(set(labels))==len(labels)
    return labels,terms


def rosters(labels,terms):
    assert labels[:159]==METHODS and len(labels)==37842
    a,b = np.array([s[:2] for s in terms]).T
    singles = a==b
    matched = np.isin(METHODS,REGRESSORS+["transport_flat"])
    common = dict(singles=singles,pairs=~singles,controls=b<149,external=b<115,matched=matched[a]&matched[b])
    out = {}
    for model in CANDIDATES:
        i = labels.index(model)
        other = np.arange(len(labels))!=i
        eligible = (a!=i)&(b!=i)
        groups = dict(common,unrestricted=other,field=eligible,own_pairs=~eligible&~singles)
        out[model] = {k:np.flatnonzero(mask&other) for k,mask in groups.items()}
    return out


def totals(p,y,ref,chrom,terms):
    """Mix independently inside one chromosome at a time, retaining all rotations."""
    roster,n = np.unique(chrom,return_counts=True)
    r = y.shape[1]
    assert r in (2,3) and p.shape[1:]==y.shape==ref.shape==(len(chrom),r)
    a,b,w = map(np.array,zip(*terms,strict=True))
    values = np.empty((r,len(n),len(terms)))
    single = np.empty((r,len(n)))
    for j,c in enumerate(roster):
        gate()
        ids = np.flatnonzero(chrom==c)
        z = np.ascontiguousarray(p[:,ids].transpose(0,2,1))
        target = y[ids].T
        single[:,j] = abs(ref[ids]-y[ids]).sum(axis=0)
        block = max(24,min(512,120000//len(ids)))
        for start in range(0,len(a),block):
            take = slice(start,start+block)
            t = w[take,None,None]
            err = t*z[a[take]]+(1.-t)*z[b[take]]
            err -= target
            values[:,j,take] = np.abs(err,out=err).sum(axis=2).T
    pooled = values.mean(0)
    rotations = values.sum(1)/n.sum()
    omitted = (pooled.sum(0)-pooled)/(n.sum()-n[:,None])
    return dict(chromosomes=roster,counts=n,rotation_sums=values,sums=pooled,reference=single,
                points=rotations.mean(0),rotation_points=rotations,omissions=omitted,
                drop_rotation=(rotations.sum(0)-rotations)/(r-1))


def bags(width,draws):
    sampled = np.random.default_rng(SEED).integers(width,size=width*draws)
    index = sampled+np.repeat(np.arange(draws)*width,width)
    counts = np.bincount(index,minlength=width*draws).reshape(draws,width)
    return np.vstack((np.ones(width),1-np.eye(width),counts))


def best(x,n,groups,weights):
    """Group competitors by shared eligibility after checking strict chromosome dominance."""
    assert len(groups)<=63 and np.all(n>0) and np.isfinite(x).all()
    point = weights[:1]@x
    bucket = np.zeros(x.shape[1],dtype=np.uint64)
    retained = {}
    for bit,(name,indices) in enumerate(groups.items()):
        winner = indices[point[0,indices].argmin()]
        margin = x[:,indices]/n[:,None] - (x[:,winner]/n)[:,None]
        keep = indices[(margin<=1.e-10).any(0)]
        retained[name] = len(keep)
        bucket[keep] |= 1<<bit
    out = {key:np.full(len(weights),np.inf) for key in groups}
    mass = weights@n
    for code in np.unique(bucket):
        if not code:
            continue
        indices = np.flatnonzero(bucket==code)
        minimum = np.full(len(weights),np.inf)
        for start in range(0,len(indices),256):
            subset = x[:,indices[start:start+256]]
            for j in range(0,len(weights),1024):
                part = slice(j,j+1024)
                scores = weights[part]@subset
                np.minimum(minimum[part],scores.min(1),out=minimum[part])
        for bit,key in enumerate(groups):
            if int(code)&(1<<bit):
                np.minimum(out[key],minimum,out=out[key])
    check = weights[:len(n)+17]@x
    for key,indices in groups.items():
        close(out[key][:len(check)],check[:,indices].min(1))
        out[key] /= mass
    return out,retained


def search(gain,model):
    xs = np.sort(gain)
    n = len(gain)
    expected,lower = {},{}
    for factor in (2,4,10,100,159,1000,37842):
        p = (.00625 if model==PRIMARY else .003125)/factor
        expected[str(factor)] = n*p
        pos = (n-1)*p
        i = int(pos)
        lower[str(factor)] = float(xs[i]+(pos-i)*(xs[i+1]-xs[i])) if n*p>=1. else None
    return dict(nonpositive=int(np.count_nonzero(gain<=0)),minimum=float(xs[0]),
                resolution=1/n,expected=expected,lower=lower)


def rank(values):
    order = np.lexsort((np.arange(len(values)),values))
    result = np.empty(len(order),dtype=np.int32)
    result[order] = np.arange(1,len(order)+1)
    return result


def average_rank(values):
    labels,inverse,counts = np.unique(values,return_inverse=True,return_counts=True)
    assert len(labels)==len(counts)
    return (np.cumsum(counts)-.5*(counts-1))[inverse]


def metrics(y,p):
    y,p = y.ravel(),p.ravel()
    e = p-y
    def corr(left,right):
        if not np.ptp(left) or not np.ptp(right):
            return None
        a,b = left-left.mean(),right-right.mean()
        return float(np.clip((a@b)/np.sqrt((a@a)*(b@b)),-1.,1.))
    agree = np.sign(y)==np.sign(p)
    return dict(observations=len(y),mae=float(abs(e).mean()),mse=float((e@e)/len(e)),
                bias=float(e.mean()),pearson=corr(y,p),spearman=corr(average_rank(y),average_rank(p)),
                sign_agreement=float(agree.mean()),sign_nonzero=float(agree[y!=0].mean()) if y.any() else None)


def replay(labels,groups,x,n,reference,draws):
    weights = bags(len(n),draws)
    mass = weights@n
    flat = {(m,k):indices for m,lists in groups.items() for k,indices in lists.items()}
    minima,retained = best(x,n,flat,weights)
    point = (weights[:1]@x)[0]/mass[0]
    omissions = (weights[1:1+len(n)]@x)/mass[1:1+len(n),None]
    winners = {k:int(ix[point[ix].argmin()]) for k,ix in flat.items()}
    singles = {i for i,name in enumerate(labels) if "%:" not in name}
    fixed = singles | set(winners.values())
    def fixed_score(i):
        return weights@x[:,i]/mass
    obs = weights@reference/mass
    result = {"reference":{"688.zero":dict(model="reference",comparison="688.zero",
              winner="688.zero",rivals=1,**differences(obs,fixed_score(labels.index("688.zero")),draws))}}
    for name in CANDIDATES:
        mine = labels.index(name)
        own = fixed_score(mine)
        rows = result[name] = {}
        for j in sorted(fixed):
            if j==mine:
                continue
            row = differences(own,fixed_score(j),draws)
            rows[labels[j]] = dict(model=name,comparison=labels[j],winner=labels[j],rivals=1,**row)
        rows["reference"] = dict(model=name,comparison="reference",winner="reference",rivals=1,
                                 **differences(own,obs,draws))
        for key,ids in groups[name].items():
            winner = winners[name,key]
            rival = minima[name,key]
            omit = ids[omissions[:,ids].argmin(1)]
            row = dict(model=name,comparison=key,winner=labels[winner],rivals=len(ids),
                       retained=retained[name,key],omission_winners=[labels[i] for i in omit],
                       **differences(own,rival,draws))
            if key in LEAD and row["gain"]>0:
                row["search"] = search(rival[-draws:]-own[-draws:],name)
            rows[key] = row
    return result


def repeat(rows):
    return any(row["gain"]>0 for name in CANDIDATES
               for key,row in rows.get(name,{}).items() if key in LEAD)


def decide(runs,sizes=(16384,65536)):
    first = str(sizes[0])
    assert first in runs
    expected = list(map(str,sizes)) if repeat(runs[first]) else [first]
    assert list(runs)==expected
    result = {level:{} for level in LEVELS}
    for model in runs[first]:
        shared = set.intersection(*(set(report[model]) for report in runs.values()))
        for level in LEVELS:
            flags = result[level][model] = {}
            for key in shared:
                good = True
                for size,report in runs.items():
                    row = report[model][key]
                    assert row["draws"]==int(size) and len(row["omissions"])
                    good &= min(row["gain"],row["lower_"+level],*row["omissions"])>0
                flags[key] = bool(good)
    return result


def joint(pair,tests):
    assert set(tests)==set(panels(pair))
    output = {}
    for tag in ("primary","sensitivity"):
        def accepted(model,level):
            return all(tests[site+"_"+tag]["all"][level][model][field]
                       for site in INDEPENDENT[pair] for field in LEAD)
        output[tag] = dict(primary=accepted(PRIMARY,"98_75"),secondary=accepted(SECONDARY,"99_375"),
                           simultaneous=all(accepted(model,"99_375") for model in CANDIDATES))
    return output


def inventory(base,files):
    for name,pin in files.items():
        path = Path(name)
        assert not path.is_absolute() and ".." not in path.parts and path.as_posix()==name
        auth(base/name,pin)


def registry(records):
    assert set(records)==set(SITES)
    for task,pins in records.items():
        assert set(pins)=={"acquisition",*LOCKS} and pins["acquisition"]==SOURCES[task][1]
        assert all(isinstance(pin,str) and len(pin)==64 and set(pin)<=set("0123456789abcdef")
                   for pin in pins.values())


def counts(values):
    assert values.dtype.kind in "iuf" and np.isfinite(values).all()
    assert values.min()>=0 and values.max()<2**53 and np.array_equal(values,np.floor(values))


def bank(refs,old,new,atlas,min_rows=10000,min_groups=20):
    """Authenticate all axes before joining columns. A reference holds two control counts only."""
    fields = {"common","chromosome","groups"}
    axis,chrom = refs[0]["common"],refs[0]["chromosome"]
    n,r = len(axis),len(refs)
    assert r in (2,3) and axis.shape==(n,) and axis.dtype.kind in "iu" and n>=min_rows
    assert axis[0]>=0 and axis[-1]<len(atlas) and (axis[1:]>axis[:-1]).all()
    assert len(set(chrom))>=min_groups and np.array_equal(chrom,atlas[axis])
    assert np.array_equal(split(chrom),refs[0]["groups"])
    for item in [*refs,old,new]:
        assert all(np.array_equal(item[k],refs[0][k]) for k in fields)
    for item in refs:
        assert set(item)==fields|{"pair"} and item["pair"].shape==(n,2)
        counts(item["pair"])
    for packet,labels in ((old,METHODS[:149]),(new,METHODS[149:])):
        assert set(packet)==fields|{"labels","predictions"} and np.array_equal(packet["labels"],labels)
        assert packet["predictions"].shape==(len(labels),n,r) and np.isfinite(packet["predictions"]).all()
    p = np.concatenate((old["predictions"],new["predictions"]))
    assert not p[METHODS.index("688.zero")].any() and (p[:115]==p[:115,:,:1]).all()
    assert np.max(abs(p[157]-.5*p[149]))<1.e-12
    assert np.max(abs(p[158]-.5*(p[149]+p[156])))<1.e-12
    return dict(common=axis,chromosome=chrom,groups=refs[0]["groups"],predictions=p)


def recover(acquired,refs):
    assert set(acquired)=={"common","raw"}
    raw = acquired["raw"]
    assert raw.shape==(len(acquired["common"]),2,2,len(refs))
    counts(raw)
    for j,item in enumerate(refs):
        assert np.array_equal(acquired["common"],item["common"])
        assert np.array_equal(raw[:,0,:,j],item["pair"])


def serial_bounds(values,n,names,groups):
    return {model+"/"+field:bound(values[:,groups[model][field]]-values[:,names.index(model),None],n,ALPHA)
            for model in CANDIDATES for field in LEAD}


def endpoint(y,p,ref,sums,n,reference,names,terms,groups,sizes):
    runs = {}
    for draws in sizes:
        rows = replay(names,groups,sums,n,reference,draws)
        runs[str(draws)] = rows
        if not repeat(rows):
            break
    order = rank(sums.sum(0)/n.sum())
    selected = set(range(len(p)))
    for model in CANDIDATES:
        selected.update(names.index(rows[model][key]["winner"]) for key in groups[model])
    measured = {"reference":metrics(y,ref)}
    for j in sorted(selected):
        a,b,w = terms[j]
        entry = metrics(y,w*p[a]+(1.-w)*p[b])
        assert abs(entry["mae"]-sums[:,j].sum()/n.sum())<1.e-9
        measured[names[j]] = dict(entry,rank=int(order[j]))
    return dict(metrics=measured,runs=runs,decisions=decide(runs,sizes)),order


def synthetic():
    """End-to-end invented observations. Check all ranks against explicit mixed losses."""
    names,terms = field(METHODS)
    groups = rosters(names,terms)
    rng = np.random.default_rng(820)
    comparisons,ranked,intervals = 0,0,0
    cases = {}
    for r,q in ((2,.1),(3,1.)):
        chrom = np.repeat(list("12345678"),3)
        axis = dict(chromosome=chrom,groups=split(chrom),common=np.arange(24))
        raw = rng.integers(1,100,size=(24,2,2,r)).astype(float)
        raw[0] = 0.
        refs = [dict(axis,pair=raw[:,0,:,j].copy()) for j in range(r)]
        y,ref = targets(raw,axis["groups"],q)
        p = rng.normal(size=(159,24,r))
        p[:115] = p[:115,:,:1]
        p[METHODS.index("688.zero")] = 0.
        # Deliberately perfect artificial forecast to exercise the larger resampling pass.
        p[149],p[157],p[158] = y,y*.5,(y+p[156])*.5
        old = dict(axis,labels=METHODS[:149],predictions=p[:149])
        new = dict(axis,labels=METHODS[149:],predictions=p[149:])
        assert np.array_equal(bank(refs,old,new,chrom,24,8)["predictions"],p)
        recover(dict(raw=raw,common=axis["common"]),refs)
        stats = totals(p,y,ref,chrom,terms)
        n = stats["counts"]
        # Explicit per-gene loss without chromosome grouping, only on tiny fixtures.
        direct = np.stack([abs(y-(w*p[a]+(1-w)*p[b])).mean(0) for a,b,w in terms])
        close(stats["rotation_points"],direct.T)
        for tag,idx in endpoints(r).items():
            sums = stats["rotation_sums"][list(idx)].mean(0)
            reference = stats["reference"][list(idx)].mean(0)
            record,order = endpoint(y[:,idx],p[:,:,idx],ref[:,idx],sums,n,reference,names,terms,groups,(32,64))
            points = sums.sum(0)/n.sum()
            close(points,direct[:,idx].mean(1))
            independent = sorted(range(len(names)),key=points.__getitem__)
            assert np.array_equal(order[independent],np.arange(1,len(order)+1))
            assert record["metrics"][PRIMARY]["rank"]==1 and list(record["runs"])==["32","64"]
            for size,rows in record["runs"].items():
                comparisons += sum(map(len,rows.values()))
                # Recompute every lead interval without using the pruning or interpolation helpers.
                samples = np.random.default_rng(SEED).integers(len(n),size=(int(size),len(n)))
                true_cost = np.stack([sums[ids].sum(0)/n[ids].sum() for ids in samples])
                for model in CANDIDATES:
                    for contest in LEAD:
                        row = rows[model][contest]
                        margin = true_cost[:,groups[model][contest]].min(1)-true_cost[:,names.index(model)]
                        for level,alpha in zip(LEVELS,(.025,.0125,.00625,.003125),strict=True):
                            close([row["lower_"+level],row["upper_"+level]],np.quantile(margin,[alpha,1-alpha]))
                            intervals += 1
            cases[str(r)+"/"+tag] = dict(metrics=len(record["metrics"]),schedules=list(record["runs"]))
            ranked += len(order)
    return dict(study=820,synthetic=True,labels=len(names),ranks_checked=ranked,
                comparisons=comparisons,intervals_checked=intervals,endpoints=cases)


EXTERNAL = {"812":"73c9142f41b97d5dfabe8c458a9b33c7b49e77d278a986830a5c00f45fa8c24b",
            "813":"503a00257b56501452e5a414b4866ff268b86374cca93f35386e1852c23286fd"}


def frozen(root,pin):
    members = {}
    for line in auth(root/"frozen.sha256",pin).read_text().splitlines():
        digest,name = line.split("  ",1)
        name = name.removeprefix("./")
        assert name not in members
        members[name] = digest
    assert {"program.json","plan.md"}<=members.keys()
    inventory(root,members)
    program = read(root/"program.json",members["program.json"])
    assert program
    inventory(REPO,program)
    return program


def procedures(review,assessment):
    assert ASSESSMENT==assessment
    assert set(frozen(HERE,review))==set(CODE)
    auth(HERE/"plan.md",PLAN)
    frozen(BASE/(PREFIX+"assessment"),assessment)
    auth(BASE/(PREFIX+"assessment")/"plan.md",SCORE_PLAN)
    return {k:frozen(BASE/(PREFIX+k),pin) for k,pin in LOCKS.items()}


def release(task,pins,programs):
    ledger = {}
    for number,kind in enumerate(("inputs","controls","model"),816):
        folder = BASE/(PREFIX+kind)/task/("issued" if number==816 else "predictions")
        note = read(folder/"issued.json",pins[kind])
        assert note["study"]==number and note["experiment"]==task and note["synthetic"] is False
        assert note["lock"]==LOCKS[kind] and note["code"]==programs[kind]
        if number==816:
            assert note["sites"]==SITES[task] and note["acquisition"]==pins["acquisition"]
            expected = {f"{site}_{j}.npz" for site,r in SITES[task].items() for j in range(r)}
        else:
            assert note["inputs"]==pins["inputs"]
            assert note["methods"]==(METHODS[:149] if number==817 else METHODS[149:])
            expected = {k+"/forecasts.npz" for k in panels(task)}
        assert set(note["files"])==expected
        inventory(folder,note["files"])
        ledger[kind] = folder,note["files"]
    return ledger


def archive(ledger,key):
    folder,files = ledger
    with np.load(auth(folder/key,files[key]),allow_pickle=False) as f:
        assert len(f.files)==len(set(f.files))
        return dict(f)


def forecast(task,key,ledger,atlas):
    site,q = panels(task)[key]
    refs = [archive(ledger["inputs"],f"{site}_{j}.npz") for j in range(SITES[task][site])]
    control,model = [archive(ledger[k],key+"/forecasts.npz") for k in ("controls","model")]
    return bank(refs,control,model,atlas)


def acquisition(task,pins):
    number,signed,lock = SOURCES[task]
    folder = BASE/("2026-12-18-systems-redistribution-external-"+task)
    auth(folder/"frozen.sha256",lock)
    assert pins["acquisition"]==signed
    note = read(folder/"issued/issued.json",signed)
    assert note["study"]==number and note["lock"]==lock and note["locks"]==EXTERNAL
    assert note["synthetic"] is False and set(note["files"])=={site+".npz" for site in SITES[task]}
    return folder/"issued",note["files"]


def prepare(task,records,programs,atlas):
    """Both tasks must pass blinded prediction checks before the selected task is unsealed."""
    registry(records)
    ledgers = {pair:release(pair,records[pair],programs) for pair in SITES}
    for pair,ledger in ledgers.items():
        axis,external = None,None
        for key in panels(pair):
            gate()
            packet = forecast(pair,key,ledger,atlas)
            if axis is None:
                axis = packet["common"]
                external = packet["predictions"][:115,:,0].copy()
            assert np.array_equal(packet["common"],axis)
            assert np.array_equal(packet["predictions"][:115,:,0],external)
            del packet
    source = acquisition(task,records[task])
    current = ledgers[task]
    observed = {}
    for site,r in SITES[task].items():
        refs = [archive(current["inputs"],f"{site}_{j}.npz") for j in range(r)]
        original = archive(source,site+".npz")
        recover(original,refs)
        observed[site] = original["raw"]
    return current,observed


def panel(packet,raw,q,report,file,names,terms,groups,sizes=(16384,65536)):
    y,ref = targets(raw,packet["groups"],q)
    p = packet["predictions"]
    expected = endpoints(p.shape[2])
    assert set(report)==set(expected)|{"totals","chromosomes","genes","q","serial"}
    assert report["q"]==q and report["genes"]==len(y)
    rebuilt = totals(p,y,ref,packet["chromosome"],terms)
    assert report["chromosomes"]==rebuilt["chromosomes"].tolist()
    with np.load(auth(file,report["totals"]),allow_pickle=False) as f:
        assert set(f.files)==set(rebuilt)|{label+"_rank" for label in expected}
        saved = {k:f[k] for k in rebuilt}
        ranks = {k:f[k+"_rank"] for k in expected}
    # Rebuild every loss first. Preserve archived summation precision for ordinal ties.
    gap = close(rebuilt,saved)
    del rebuilt
    n = saved["counts"]
    serial = serial_bounds(saved["sums"],n,names,groups)
    gap = max(gap,close(serial,report["serial"]))
    summary = dict(genes=len(y),chromosomes=len(n),checked_rows=0,ranks_checked=0,metrics_checked=0)
    decisions,cache = {},{}
    for label,idx in expected.items():
        gate()
        if idx not in cache:
            sums = saved["rotation_sums"][list(idx)].mean(0)
            reference = saved["reference"][list(idx)].mean(0)
            cache[idx] = endpoint(y[:,idx],p[:,:,idx],ref[:,idx],sums,n,reference,names,terms,groups,sizes)
        result,order = cache[idx]
        assert ranks[label].dtype.kind in "iu" and np.array_equal(order,ranks[label])
        gap = max(gap,close(result,report[label]))
        runs = result["runs"]
        summary["checked_rows"] += sum(len(items) for record in runs.values() for items in record.values())
        summary["ranks_checked"] += len(order)
        summary["metrics_checked"] += len(result["metrics"])
        decisions[label] = result["decisions"]
        summary[label] = {m:dict(rank=int(order[names.index(m)]),
            leads={k:{size:{field:items[m][k][field] for field in
                   ("winner","loss","rival_loss","gain","gain_pct","lower_98_75","lower_99_375",
                    "upper_98_75","upper_99_375")} for size,items in runs.items()}
                   for k in LEAD}) for m in CANDIDATES}
    return decisions,dict(summary,max_difference=gap)


def check(review,task,records,assessment,score):
    assert __debug__ and task in SITES
    programs = procedures(review,assessment)
    metadata = BASE/"2026-12-18-systems-atlas/issued/metadata.npz"
    with np.load(auth(metadata,ATLAS),allow_pickle=False) as f:
        atlas = f["chromosome"]
    assert len(atlas)==19301
    ledger,observed = prepare(task,records,programs,atlas)
    source = BASE/(PREFIX+"assessment")/task/"scores"
    with gzip.open(auth(source/"comparisons.json.gz",score),"rt") as stream:
        report = json.load(stream)
    names,terms = field(METHODS)
    groups = rosters(names,terms)
    signature = dict(study=819,plan=SCORE_PLAN,experiment=task,registry=records,lock=assessment,
                     locks=LOCKS,nominee=PRIMARY,secondary=SECONDARY,names=METHODS,labels=names,seed=SEED)
    assert all(report[k]==value for k,value in signature.items())
    assert set(report["panels"])==set(panels(task))
    close(groups,report["groups"])
    inference,verified = {},{}
    for key,(site,q) in panels(task).items():
        gate()
        packet = forecast(task,key,ledger,atlas)
        inference[key],verified[key] = panel(packet,observed[site],q,report["panels"][key],source/(key+".npz"),
                                             names,terms,groups)
        print("Verified",key,verified[key]["ranks_checked"],flush=True)
        del packet
    decisions = joint(task,inference)
    assert decisions==report["decisions"] and programs==procedures(review,assessment)
    total = {field:sum(record[field] for record in verified.values())
             for field in ("checked_rows","ranks_checked","metrics_checked")}
    return dict(study=820,experiment=task,registry=records,assessment=score,review=review,lock=assessment,
                field=len(names),control_pairs=sum(SITES[task].values()),panels=verified,
                decisions=decisions,independent=True,**total)


def combine(review,drug,state):
    paired = {task:read(HERE/(task+".json"),pin) for task,pin in (("drug",drug),("state",state))}
    for task,record in paired.items():
        assert record["study"]==820 and record["review"]==review and record["experiment"]==task
    assert paired["drug"]["registry"]==paired["state"]["registry"]
    decisions = {task:record["decisions"] for task,record in paired.items()}
    simultaneous = {scale:all(item[scale]["simultaneous"] for item in decisions.values())
                    for scale in ("primary","sensitivity")}
    return dict(study=820,review=review,pairs={"drug":drug,"state":state},decisions=decisions,
                simultaneous=simultaneous)


def main(args):
    if not __debug__:
        raise ValueError("Assertions are required")
    if args==["synthetic"]:
        print(json.dumps(synthetic(),indent=2,sort_keys=True,allow_nan=False))
        return
    review,task,*pins = args
    if task=="both":
        frozen(HERE,review)
        record = combine(review,*pins)
        filename = "verification.json"
    else:
        registry_json,assessment,score = pins
        record = check(review,task,json.loads(registry_json),assessment,score)
        filename = task+".json"
    path = HERE/filename
    with path.open("x") as stream:
        print(json.dumps(record,indent=2,sort_keys=True,allow_nan=False),file=stream)
    print(hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)


if __name__=="__main__":
    main(sys.argv[1:])
